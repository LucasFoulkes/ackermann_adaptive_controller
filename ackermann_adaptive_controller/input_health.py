"""Acquisition-time and frame checks for control odometry."""
import math
import time

# s the ROS clock must run forward again after it went back before odometry is accepted again
# (the node then restarts the learner's time base: node._restart_clock).
CLOCK_RECOVER_T = 2.0


class OdomHealth:
    def __init__(self, max_age, odom_frame, base_frame):
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError('odom_max_age must be positive and finite')
        self.max_age = max_age
        self.odom_frame, self.base_frame = odom_frame, base_frame
        self.stamp = self.arrival = self.last_clock = None
        self.reason = 'waiting for odometry'
        self.clock_fault = False
        self._clock_ok_since = None
        self.restarted = False     # set when a clock fault cleared; the node takes it

    def accept(self, msg, now):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = msg.pose.pose
        q = pose.orientation
        values = (stamp, now, pose.position.x, pose.position.y, pose.position.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in values):
            self.reason = 'non-finite odometry'
            return False
        if self.last_clock is not None and now < self.last_clock:
            self.stamp = self.arrival = None
            self.last_clock = now
            self.clock_fault, self._clock_ok_since = True, None
            self.reason = 'clock went back; waiting for it to run forward'
            return False
        self.last_clock = now
        if self.clock_fault:
            # Refused (output zero) until the clock has run forward for a while: a clock
            # that went back once (a bag looping, a time sync stepping it) is not a broken one.
            if self._clock_ok_since is None:
                self._clock_ok_since = now
            if now - self._clock_ok_since < CLOCK_RECOVER_T:
                return False
            self.clock_fault, self._clock_ok_since, self.restarted = False, None, True
        if not 0 <= now-stamp <= self.max_age:
            self.reason = 'odometry acquisition stale or future'
            return False
        if msg.header.frame_id != self.odom_frame or msg.child_frame_id != self.base_frame:
            self.reason = 'odometry frame mismatch'
            return False
        if abs(sum(v*v for v in (q.x,q.y,q.z,q.w))-1.0) > .05:
            self.reason = 'invalid odometry orientation'
            return False
        if self.stamp is not None and stamp <= self.stamp:
            self.reason = 'odometry timestamp did not advance'
            return False
        self.stamp, self.arrival = stamp, time.monotonic()
        self.reason = 'ok'
        return True

    def fresh(self, now):
        return (self.reason == 'ok' and self.stamp is not None
                and 0 <= now-self.stamp <= self.max_age
                and 0 <= time.monotonic()-self.arrival <= self.max_age)
