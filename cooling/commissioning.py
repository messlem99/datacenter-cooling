"""Execute rack controllers against a virtual PLC and equipment model."""

from collections import Counter
from math import nan
from time import monotonic, sleep

from .controller import DT_S, LIMIT_C, MIN_FAN, TARGET_C
from .modbus import Client, RegisterBank, virtual_device
from .rack_control import PIDGains, RackController
from .twin import CHILLER_MAX_W, POWER_SCALE_W, DataCenterTwin


COMMAND_ADDRESS = 64
UNAVAILABLE = 0xFFFF
SENSOR_FAULT = range(16, 23)
COMMS_FAULT = range(35, 44)
ACTUATOR_FAULT = range(53, 65)
COMMS_DELAY = 3
WATCHDOG_INTERVALS = 2


def encode(value):
    return round(value * 100)


def decode(value):
    return nan if value == UNAVAILABLE else value / 100


class VirtualPLC:
    def __init__(self, racks):
        self.count = len(racks)
        self.bank = RegisterBank()
        self.last_command = (1.0,) * self.count
        self.last_tick = -WATCHDOG_INTERVALS
        self.last_received = None

    def publish(self, tick, racks, load, faults):
        frame = [tick]
        for idx, (rack, heat) in enumerate(zip(racks, load, strict=True)):
            temperature = (
                UNAVAILABLE if faults and idx == 1 and tick in SENSOR_FAULT else encode(rack.core_c)
            )
            frame.extend((temperature, encode(rack.exhaust_c), encode(heat), encode(rack.duty)))
        self.bank.write(0, frame)

    def consume(self, tick):
        sequence, *commands = self.bank.read(COMMAND_ADDRESS, 1 + self.count)
        if sequence != self.last_received and sequence <= tick:
            self.last_received = sequence
            if (
                self.last_tick < sequence
                and tick - sequence < WATCHDOG_INTERVALS
                and all(25 <= duty <= 100 for duty in commands)
            ):
                self.last_tick = sequence
                self.last_command = tuple(decode(duty) for duty in commands)
        expired = tick - self.last_tick >= WATCHDOG_INTERVALS
        return ((1.0,) * self.count if expired else self.last_command), expired


def control_frame(frame, controllers):
    commands = []
    for idx, controller in enumerate(controllers):
        values = frame[1 + 4 * idx : 5 + 4 * idx]
        commands.append(controller.command(*(decode(value) for value in values)))
    return commands


def simulate(
    loads,
    policy,
    target,
    model,
    *,
    network=False,
    faults=False,
    pace=0.0,
    racks=None,
    gains=PIDGains(),
    coil_max_w=CHILLER_MAX_W
):
    twin = (
        DataCenterTwin(coil_max_w=coil_max_w)
        if racks is None
        else DataCenterTwin(racks, coil_max_w=coil_max_w)
    )
    controllers = [RackController(spec, policy, target, model, gains) for spec in twin.specs]
    plc = VirtualPLC(twin.racks)
    if not network:
        return execute(loads, controllers, twin, plc, None, faults, pace)
    with virtual_device(plc.bank) as address:
        client = Client(address)
        try:
            return execute(loads, controllers, twin, plc, client, faults, pace)
        finally:
            client.close()


def execute(loads, controllers, twin, plc, client, faults, pace):
    events = []
    peaks = [rack.core_c for rack in twin.racks]
    modes = Counter()
    cooling_wh = fan_wh = 0.0
    excess_deg_min = 0.0
    above_target_rack_s = 0
    total_budget = unserved_wh = peak_combined = peak_coil = 0.0
    limit_samples = 0
    deadline_misses = 0
    worst_cycle_ms = 0.0
    origin = monotonic()
    queue = []
    for tick, load in enumerate(loads):
        heat = tuple(map(float, load))
        start = monotonic()
        plc.publish(tick, twin.racks, heat, faults)
        frame = (
            client.read(0, 1 + 4 * len(controllers))
            if client
            else plc.bank.read(0, 1 + 4 * len(controllers))
        )
        commands = control_frame(frame, controllers)
        values = (frame[0], *(encode(c.fan) for c in commands))
        arrival = tick + COMMS_DELAY if faults and tick in COMMS_FAULT else tick
        queue.append((arrival, values))
        for due, packet in queue:
            if due == tick:
                if client:
                    client.write(COMMAND_ADDRESS, packet)
                else:
                    plc.bank.write(COMMAND_ADDRESS, packet)
        queue = [item for item in queue if item[0] > tick]
        fan, expired = plc.consume(tick)
        capped = faults and tick in ACTUATOR_FAULT
        caps = (0.38,) + (1.0,) * (len(twin.racks) - 1) if capped else None
        airflow = (0.70,) + (1.0,) * (len(twin.racks) - 1) if capped else None
        before = tuple(rack.core_c for rack in twin.racks)
        power = twin.step(heat, fan, tick * DT_S, airflow=airflow, caps=caps)
        cooling_wh += power.total_w * DT_S / 3600
        fan_wh += power.fan_w * DT_S / 3600
        total_it_w = sum(heat) * POWER_SCALE_W
        total_budget += power.compute_w * DT_S / 3600
        unserved_wh += (total_it_w - power.compute_w) * DT_S / 3600
        peak_combined = max(peak_combined, power.compute_w + power.total_w)
        peak_coil = max(peak_coil, power.coil_thermal_w)
        limit_samples += sum(t >= LIMIT_C for t in before)
        above_target_rack_s += DT_S * sum(t > TARGET_C for t in before)
        excess_deg_min += DT_S * sum(max(0, t - TARGET_C) for t in before) / 60
        peaks = [max(peak, rack.core_c) for peak, rack in zip(peaks, twin.racks, strict=True)]
        for idx, (rack, command) in enumerate(zip(twin.racks, commands, strict=True)):
            modes[command.mode] += 1
            if faults:
                events.append(
                    {
                        "time_s": tick * DT_S,
                        "rack": idx + 1,
                        "temperature_c": round(before[idx], 3),
                        "commanded_duty": round(command.fan, 4),
                        "applied_duty": round(rack.duty, 4),
                        "mode": command.mode,
                        "watchdog": int(expired),
                        "actuator_fault": int(capped and idx == 0),
                    }
                )
        finished = monotonic()
        worst_cycle_ms = max(worst_cycle_ms, 1000 * (finished - start))
        if pace:
            deadline = origin + (tick + 1) * pace
            remaining = deadline - finished
            if remaining > 0:
                sleep(remaining)
            else:
                deadline_misses += 1
    limit_samples += sum(rack.core_c >= LIMIT_C for rack in twin.racks)
    return {
        "cooling_wh": round(cooling_wh, 4),
        "fan_wh": round(fan_wh, 4),
        "compute_wh": round(total_budget, 4),
        "unserved_workload_wh": round(max(0, unserved_wh), 4),
        "peak_combined_w": round(peak_combined, 2),
        "peak_coil_thermal_w": round(peak_coil, 2),
        "tripped_racks": sum(rack.heat_isolated for rack in twin.racks),
        "peak_c": round(max(peaks), 4),
        "time_above_target_rack_s": above_target_rack_s,
        "exposure_c_min": round(excess_deg_min, 4),
        "limit_samples": limit_samples,
        "protective_updates": modes["protective"],
        "fallback_updates": modes["fallback"],
        "deadline_misses": deadline_misses,
        "worst_cycle_ms": round(worst_cycle_ms, 3),
    }, events
