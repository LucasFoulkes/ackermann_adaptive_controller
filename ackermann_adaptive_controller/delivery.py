"""Actuator delivery acknowledgments from the Pico driver.

An acknowledgment says a command was written to the serial link, not that
the wheels moved. The commands themselves go into the core's history; this
only validates them and says whether delivery is currently alive: without
it the controller stops actuating and stops learning.
"""
import math
import time


class Delivery:
    def __init__(self, timeout=0.3):
        self.timeout = timeout
        self.stamp = self.arrival = None
        self.connected = False

    def accept(self, msg, now):
        """(stamp, steering, throttle) actually on the wire, or None if the
        message is stale, out of order or malformed. A disconnected or
        inactive channel is on the wire as zero."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not all(math.isfinite(v) for v in (stamp, msg.steering, msg.throttle, now)):
            return None
        if not 0.0 <= now - stamp <= self.timeout or (self.stamp is not None and stamp <= self.stamp):
            return None
        if abs(msg.steering) > 2.0 or abs(msg.throttle) > 1.0:
            return None
        steering = msg.steering if msg.connected and msg.steering_active else 0.0
        throttle = msg.throttle if msg.connected and msg.throttle_active else 0.0
        self.stamp, self.arrival = stamp, time.monotonic()
        self.connected = msg.connected and not msg.command_conflict
        return stamp, float(steering), float(throttle)

    def fresh(self, now):
        return (self.connected and self.stamp is not None
                and 0.0 <= now - self.stamp <= self.timeout
                and time.monotonic() - self.arrival <= self.timeout)
