"""Loopback Modbus TCP register transport for virtual commissioning.

Only holding-register reads and atomic multiple-register writes are exposed.
"""

from contextlib import contextmanager
from socket import create_connection
from socketserver import BaseRequestHandler, TCPServer, ThreadingMixIn
from struct import pack, unpack
from threading import Lock, Thread


READ = 3
WRITE = 16


def receive(sock, size):
    parts = bytearray()
    while len(parts) < size:
        data = sock.recv(size - len(parts))
        if not data:
            raise ConnectionError("Modbus peer closed the connection")
        parts.extend(data)
    return bytes(parts)


class RegisterBank:
    def __init__(self, size=128):
        self.data = [0] * size
        self.lock = Lock()

    def read(self, address, count):
        with self.lock:
            return tuple(self.data[address : address + count])

    def write(self, address, values):
        with self.lock:
            self.data[address : address + len(values)] = values


def handle(function, body, bank):
    if function == READ and len(body) == 4:
        address, count = unpack(">HH", body)
        if 1 <= count <= 125 and address + count <= len(bank.data):
            return pack(f">B{count}H", 2 * count, *bank.read(address, count))
        return 2
    if function == WRITE and len(body) >= 5:
        address, count, size = unpack(">HHB", body[:5])
        if size != count * 2 or len(body) != size + 5 or not 1 <= count <= 123:
            return 3
        if address < 64 or address + count > len(bank.data):
            return 2
        bank.write(address, unpack(f">{count}H", body[5:]))
        return body[:4]
    return 3 if function in (READ, WRITE) else 1


class Handler(BaseRequestHandler):
    def handle(self):
        sock = self.request
        sock.settimeout(12.0)
        while True:
            try:
                transaction, protocol, length, unit = unpack(">HHHB", receive(sock, 7))
                if protocol or unit != 1 or not 2 <= length <= 254:
                    return
                function, *body = receive(sock, length - 1)
                result = handle(function, bytes(body), self.server.bank)
                payload = (
                    bytes((function | 128, result))
                    if isinstance(result, int)
                    else bytes((function,)) + result
                )
                sock.sendall(pack(">HHHB", transaction, 0, len(payload) + 1, unit) + payload)
            except OSError:
                return


class Server(ThreadingMixIn, TCPServer):
    daemon_threads = True


@contextmanager
def virtual_device(bank):
    with Server(("127.0.0.1", 0), Handler) as server:
        server.bank = bank
        worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            worker.join()


class Client:
    def __init__(self, address):
        self.socket = create_connection(address, timeout=1.0)
        self.transaction = 0

    def close(self):
        self.socket.close()

    def exchange(self, function, body):
        self.transaction = (self.transaction + 1) % 65536
        self.socket.sendall(pack(">HHHBB", self.transaction, 0, len(body) + 2, 1, function) + body)
        transaction, protocol, length, unit = unpack(">HHHB", receive(self.socket, 7))
        if (transaction, protocol, unit) != (self.transaction, 0, 1) or not 2 <= length <= 254:
            raise ConnectionError("Invalid Modbus response header")
        response = receive(self.socket, length - 1)
        if response[0] != function:
            raise ConnectionError(f"Modbus exception {response[-1]}")
        return response[1:]

    def read(self, address, count):
        response = self.exchange(READ, pack(">HH", address, count))
        if response[0] != 2 * count or len(response) != 1 + 2 * count:
            raise ConnectionError("Invalid Modbus register count")
        return unpack(f">{count}H", response[1:])

    def write(self, address, values):
        header = pack(">HH", address, len(values))
        response = self.exchange(
            WRITE, header + pack(f">B{len(values)}H", len(values) * 2, *values)
        )
        if response != header:
            raise ConnectionError("Invalid Modbus write acknowledgement")
