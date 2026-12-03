"""Commission the loopback Modbus watchdog with independently scheduled processes."""

import argparse
from multiprocessing import get_context
from os import getpid
from pathlib import Path
from time import monotonic

from .commissioning import COMMAND_ADDRESS, VirtualPLC, control_frame, encode
from .controller import DT_S
from .modbus import Client, virtual_device
from .rack_control import RackController
from .simulation import write_csv
from .twin import RACKS, DataCenterTwin


def run_plc(period, stop, monitor):
    twin = DataCenterTwin()
    plc = VirtualPLC(twin.racks)
    load = (18.0, 20.0, 22.0)
    with virtual_device(plc.bank) as address:
        monitor.send(address)
        origin = monotonic()
        tick = 0
        while not stop.is_set():
            plc.publish(tick, twin.racks, load, faults=False)
            deadline = origin + (tick + 1) * period
            if stop.wait(max(0.0, deadline - monotonic())):
                break
            requested, expired = plc.consume(tick)
            twin.step(load, requested, tick * DT_S)
            monitor.send(
                {
                    "tick": tick,
                    "elapsed_s": round(monotonic() - origin, 6),
                    "plc_pid": getpid(),
                    "last_command_tick": plc.last_tick,
                    "watchdog": int(expired),
                    "requested_duty_pct": encode(requested[0]),
                    "applied_duty_pct": encode(twin.racks[0].duty),
                }
            )
            tick += 1


def run_controller(address, period, messages):
    controllers = [RackController(spec, "pid", 36.0, None) for spec in RACKS]
    client = None
    last_sequence = None
    disconnected = False
    try:
        while True:
            if messages.poll(period / 4):
                instruction = messages.recv()
                if instruction == "stop":
                    return
                disconnected = instruction == "disconnect"
                if disconnected:
                    if client is not None:
                        client.close()
                        client = None
                    messages.send("closed")
            if disconnected:
                continue
            try:
                if client is None:
                    client = Client(address)
                frame = client.read(0, 1 + 4 * len(controllers))
                if frame[0] != last_sequence:
                    commands = control_frame(frame, controllers)
                    client.write(
                        COMMAND_ADDRESS, (frame[0], *(encode(command.fan) for command in commands))
                    )
                    last_sequence = frame[0]
            except OSError:
                if client is not None:
                    client.close()
                    client = None
    finally:
        if client is not None:
            client.close()
        messages.close()


def commission(period=0.1):
    """Return PLC observations from process termination, restart and socket closure."""
    ctx = get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    stop = ctx.Event()
    plc = ctx.Process(target=run_plc, args=(period, stop, writer))
    rows = []
    workers = []

    def next_message(timeout):
        if not reader.poll(timeout):
            raise TimeoutError("The virtual PLC did not report progress")
        return reader.recv()

    def await_sample(phase, worker, condition):
        until = monotonic() + 8.0 + 5 * period
        while monotonic() < until:
            row = next_message(max(0.0, until - monotonic()))
            row.update(phase=phase, controller_pid=worker.pid)
            rows.append(row)
            if condition(row):
                return row
        raise TimeoutError(f"Unobserved commissioning phase: {phase}")

    def start_controller(address):
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=run_controller, args=(address, period, child))
        worker.start()
        child.close()
        workers.append((worker, parent))
        return worker, parent

    def controlled(row):
        return not row["watchdog"] and row["requested_duty_pct"] < 100

    def expired(row):
        return row["watchdog"] and row["requested_duty_pct"] == 100

    plc.start()
    writer.close()
    try:
        address = next_message(12)
        first, _ = start_controller(address)
        await_sample("operating", first, controlled)
        first.kill()
        first.join(3)
        if first.exitcode in (None, 0):
            raise RuntimeError("The controller did not terminate abruptly")
        await_sample("process_crash", first, expired)
        restarted, control = start_controller(address)
        await_sample("process_restart", restarted, controlled)

        control.send("disconnect")
        if not control.poll(4 + period) or control.recv() != "closed":
            raise TimeoutError("The controller socket did not close")
        await_sample("tcp_disconnection", restarted, expired)
        control.send("reconnect")
        await_sample("tcp_reconnection", restarted, controlled)
        return rows
    finally:
        stop.set()
        for worker, control in workers:
            if worker.is_alive():
                try:
                    control.send("stop")
                except OSError:
                    pass
            control.close()
        for worker in (*(worker for worker, _ in workers), plc):
            worker.join(3)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("results/digital-twin/resilience.csv"))
    args = parser.parse_args()
    if not 0.05 <= args.period <= 5:
        parser.error("period must be between 0.05 and 5 seconds")
    rows = commission(args.period)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
