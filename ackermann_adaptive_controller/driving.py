"""Actuator tracking, launch, reversal, and stall handling.

DrivingControl supplies the control law to AdaptiveCore; learning and input
processing remain in the core. No ROS or hardware I/O runs here.
"""
import math
from .math_utils import finite, clamp, wrap, sgn, sane_gain_cells

GRAVITY = 9.81

RUN = 'RUN'
CAL = 'CAL'

class DrivingControl:
    def _lon_divisor(self, b0, lon_ok):
        """What one m/s^2 of PI demand costs in wire: demand / this.

        Ranked by how directly the number was measured:

        1. The last fitted b0 that passed every sanity gate (persisted or
           restored) -- vetted.
        2. The gain probe's live wire-to-acceleration slope -- a direct
           measurement, but on this sensor it has twice read 2-3x high
           while its window filled (closed-loop bias, 09-01/02).
        3. Nothing measured yet: TWICE the declared prior, the top of the
           same factor-two band a measured anchor is granted. kp is
           derived to put the loop at half its delay margin when this
           divisor equals the true gain; a divisor N times too SMALL
           multiplies the loop gain N times (the 08-31 01:08 from-zero
           limit cycle: divisor floored at 1.0, plant measuring ~5),
           while one too large merely answers slowly and is corrected by
           the probe within its first steady window. Under total
           ignorance, err on strong.

        A plausible live fit may then scale the anchor by the usual
        factor-two trust band; an implausible one gets no vote (clamping
        junk INTO the band still dragged the divisor to its floor).
        """
        p = self.policy
        # The sanity-gated fit outranks the probe once it exists: on this
        # sensor the probe has read 9.9 and 11.2 against a trace of ~4.6
        # at the start of two drives (closed-loop bias while its window
        # fills), while the vetted fit sat at 4.3-4.7 -- and a divisor
        # twice too large merely answers slowly, but the point of the
        # anchor is to be the number that has passed every gate.
        ref = self._b0_ref or self.gain_probe.b0
        if not ref:
            return 2.0 * p.prior_b0
        if lon_ok:
            return clamp(b0, 0.5 * ref, 2.0 * ref)
        return ref

    def gravity_wire(self):
        """Wire that cancels gravity along the track (uphill positive),
        through the same guarded gain the feedback uses."""
        b0 = self._lon_divisor(self.model.b0, self.ready_lon and self.lon_plausible())
        return clamp(-GRAVITY * self.grade / b0, -1.0, 1.0)

    def _static_wire_cap(self, s_dir):
        """The wire that HOLDS a speed cannot exceed the wire that
        measurably breaks the car free -- whatever a fit or a probe says.
        Before any dead-band evidence: launch floor plus margin."""
        raw_band = self.deadband.raw(s_dir) if s_dir else None
        return raw_band if raw_band is not None \
            else self.policy.launch_floor + self.policy.launch_cap_margin

    def _lon_feedforward_trusted(self, direction, speed):
        """Reject fitted braking when observations show positive cruise effort.

        Gain probes can be biased in closed loop, so gain disagreement alone
        does not discard an otherwise useful equilibrium fit.
        """
        if not (self.policy.use_learned_lon and self.ready_lon and self.lon_plausible()):
            return False
        b0, b1, b2, b3 = self.rls_lon.theta
        v = speed if self.vl_lo is None else clamp(speed, self.vl_lo, self.vl_hi)
        ff = -(b1 + b2 * v * abs(v) + b3 * direction) / b0 * direction
        eq = self.gain_probe.eq(direction) if direction else None
        # A contradictory fit falls back to measured cruise plus PI. The
        # fallback transfers equilibrium changes into trim without a step.
        if not finite(ff) or (eq is not None and eq > 0.0 and ff <= 0.0):
            return False
        # A static friction/bias estimate over twice observed total cruise
        # effort contradicts this direction's evidence. Do not compare the
        # quadratic drag term to a median collected at other speeds, or
        # reject a small static term on a low-friction vehicle.
        # Opposite-direction evidence is only a bootstrap, not a veto.
        window = self.gain_probe.eq_fwd if direction > 0.0 else self.gain_probe.eq_rev
        if direction and window.confirmed and window.value > 0.0:
            static = -(b1 + b3 * direction) / b0 * direction
            # Collinear terms can cancel: judge their actual sum too.
            return min(static, ff) <= 2.0 * window.value
        return True

    def _reversal_command(self, v, cmd_v, dt):
        """Brake to rest and drain delayed commands before starting the new leg."""
        direction = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        if self._reversal_target and direction != self._reversal_target:
            self._reversal_target = 0.0
            self._reversal_still = 0.0
        changing = bool(direction and self._cmd_dir and direction != self._cmd_dir)
        if not self._reversal_target and changing and v * direction < -self.gate_d:
            self._reversal_target = direction
            self._reversal_still = 0.0
        if not self._reversal_target:
            return None
        self.iv = 0.0
        self._floor = self._cap = self._floor_dir = 0.0
        self._ff_wire = 0.0
        self._steer_wait = False
        stop_speed = max(0.3 * self.gate_d, 3.0 * self.sigma_v)
        if abs(v) <= stop_speed:
            self._reversal_still += dt
        else:
            self._reversal_still = 0.0
        if self._reversal_still >= max(2.0 * dt, self.lon_bank.delay + self.policy.tau_d):
            self._reversal_target = 0.0
            self._reversal_still = 0.0
            self.rolling = False
            self._roll_run = 0
            self._cmd_dir = direction
            return None
        # Feedback targets ZERO while braking, never the opposite cruise speed.
        # Hold the steering until stopped; yaw trim must not learn across a cusp.
        divisor = self._lon_divisor(self.model.b0, self.lon_plausible())
        brake_time = max(dt, self.lon_bank.delay + self.policy.tau_d)
        brake = (0.0 if abs(v) <= stop_speed else
                 clamp(-v / (divisor * brake_time), -1.0, 1.0))
        return self.prev_us, clamp(brake + self.gravity_wire(), -1.0, 1.0)

    def _run(self, v, cmd_v, cmd_w, dt):
        """Invert the learned model and add integral trim."""
        p = self.policy
        reversal = self._reversal_command(v, cmd_v, dt)
        if reversal is not None:
            return reversal
        a0l, a0r, a0l_rev, a0r_rev, a1, a2 = self.rls_lat.theta
        b0, b1, b2, b3 = self.rls_lon.theta

        # --- steering -----------------------------------------------------
        # sgn(v) is zero at standstill, which would divide by zero; fall back
        # to the commanded direction, then to forward.
        # The floor is a fraction of the operating speed; the 1 mm/s under
        # it only guards the division for a car that has never moved.
        v_floor = max(self.v_eff_floor, 1e-3)
        if abs(cmd_v) > v_floor:
            v_eff = cmd_v
        else:
            direction = sgn(v) or sgn(cmd_v) or 1.0
            v_eff = direction * max(abs(v), v_floor)

        # Ask for no more curvature than the vehicle is believed to have.
        # Without this the inversion winds the trim integrator up against a
        # saturated steering command it can never satisfy.
        #
        # Evaluated at v_eff, not the raw sample speed, here and in the
        # speed term of the inversion below. Pose-differenced odometry
        # spikes under motion: the 2026-08-29 12:04 run had |v| above the
        # command by 0.2 m/s on 10% of commanded ticks (single-tick peaks to
        # 1.15 m/s against 0.32 commanded; MOLA at rest is quiet, p99 1.5 cm)
        # and with a2 at -3.0 a 0.7 m/s tick took the span from 2.1 to 0.9
        # -- a 1.4x median, 2.1x p90 steering-gain kick on those ticks, and
        # the same tick shrank kappa_max under the demand. The commanded
        # speed is what the car is about to do; the learner keeps the raw
        # speed (filtering a regressor biases RLS).
        kappa_max = self.envelope.max_curvature(self.model, v_eff,
                                                derate=False)
        kappa_des = clamp(cmd_w / v_eff, -kappa_max, kappa_max)
        # The trim compares the yaw the car shows NOW with the curvature
        # that was commanded one learned delay plus the servo constant
        # AGO -- the command that caused it. That replaces the settling
        # freeze (integrate nothing for a delay after a "meaningful" step):
        # the follower's command jitters by more than the freeze
        # threshold on 16% of ticks, which held the trim frozen 41% of
        # the 09-01 21:00 drive, and the rest of the time it integrated
        # an error that was transport delay.
        L_lat = self.lat_bank.delay + p.tau_s
        # the trim cell: travel direction by v_eff, steering side by the
        # commanded curvature (straight keeps the last side)
        self._iw_key = (sgn(v_eff) or 1.0,
                        sgn(kappa_des) or self._iw_key[1])
        self._kappa_hist.append((self.now, kappa_des, self._iw_key))
        while self._kappa_hist \
                and self.now - self._kappa_hist[0][0] > 2.0 * L_lat + 1.0:
            self._kappa_hist.popleft()
        kappa_delayed = None
        for stamp, k, key in reversed(self._kappa_hist):
            if stamp <= self.now - L_lat:
                # ...and from the SAME cell: for one delay after a moving
                # reversal the yaw still answers the previous leg's
                # command, which would be integrated into the new cell
                if key == self._iw_key:
                    kappa_delayed = k
                break
        # ...and it is a CURVATURE error, psidot/v against kappa, not a
        # yaw-rate error. The car ran 1.24x its commanded speed (median)
        # while turning on 09-01: at perfect curvature that is 24% more
        # yaw than commanded, and a yaw-rate trim wound the steering OUT
        # on every overspeed launch -- the car ran wide on the very turns
        # the planner drew at its minimum radius. Speed error is the
        # throttle loop's problem; the steering's is curvature. Signed v,
        # so the correction does not invert in reverse; weighted by
        # |v| / v_op below the operating speed so the gain never exceeds
        # ki_w (as the yaw-rate form's v_op floor did).
        # Anti-windup. Integrating a yaw error the servo cannot act on (at
        # lock, or stationary) only winds the trim to its clamp; the flight
        # log had it pinned 90% of the time, biasing every turn one way and
        # unwinding slowly when the demand flipped -- "all left, all right".
        saturated = abs(self.prev_us) >= 0.95
        if not saturated and kappa_delayed is not None \
                and v * v_eff > 0.0 and abs(v) > 0.5 * self.gate_d:
            kappa_meas = self.psidot / (sgn(v_eff) * abs(v))
            weight = min(1.0, abs(v) / max(self.v_op, 1e-3))
            self.iw = clamp(
                self.iw + self.ki_w * weight * (kappa_delayed - kappa_meas)
                * dt, -p.iw_max, p.iw_max)
        # Physically impossible coefficients are clamped HERE rather than in
        # the estimator: projecting every RLS update biases the fit, but a
        # wrong-signed coefficient must never reach an actuator.
        #
        # Longitudinal is different: b1/b2/b3 are nearly collinear at any
        # one cruise speed, so their individual signs are partly arbitrary
        # while their SUM is pinned by the data. Sign-clamping one of them
        # (the old b2/b3 clamps here) made the inversion inconsistent with
        # its own fit and shifted the equilibrium: on the robot a fitted
        # b2 of +0.5..+2.5 was being zeroed and cruise ran 15-37% over the
        # commanded speed. The throttle inversion now uses the fitted sum
        # verbatim, evaluated only inside the speed range it was fitted on.
        a2 = min(a2, 0.0)     # cornering does not improve with speed
        b0 = max(b0, 0.0)     # more throttle cannot mean less acceleration

        # Until the data has genuinely covered a range of steering commands,
        # the learned split of a0/a1/a2 is arbitrary -- steer through the
        # prior gain instead of inverting it. The learner keeps running the
        # whole time; only the INVERSION waits for evidence.
        if not self.ready_lat:
            a0l = a0r = a0l_rev = a0r_rev = self.prior_a0
            a1 = a2 = 0.0
        else:
            # A minority-sign cell is a poisoned fit, not a vehicle (see
            # sane_gain_cells): steer that quadrant through the (signed)
            # prior.
            a0l, a0r, a0l_rev, a0r_rev = sane_gain_cells(
                (a0l, a0r, a0l_rev, a0r_rev), self.prior_a0)

        # The net curvature the wire must produce picks the steering side,
        # and the direction the car is about to travel (v_eff's sign, which
        # already resolved the standstill case above) picks forward or
        # reverse gains: the same wire steers measurably differently
        # backing up (reverse-left 0.73x forward, 08-23 logs).
        knet = kappa_des + self.iw - a1
        if v_eff >= 0.0:
            a0_dir = a0l if knet >= 0.0 else a0r
        else:
            a0_dir = a0l_rev if knet >= 0.0 else a0r_rev
        span = a0_dir + a2 * v_eff * v_eff
        # Collapsed means the EFFECTIVE gain at this speed, not a0 alone:
        # a dead servo's fit lands wherever the collinear a0/a2 split
        # happens to sit (a0l 0.06 with a2 -0.24 cancelling it at 0.5 m/s
        # on the bench, 08-29) -- the same zero, a different address.
        if abs(a0_dir) > p.den_min and abs(span) > p.den_min:
            self.steering_fault = False
            # Understeer may reduce the gain but not erase it, and certainly
            # not invert it -- an inverted denominator steers the wrong way.
            floor = p.span_floor * abs(a0_dir)
            den = span if abs(span) >= floor and span * a0_dir > 0.0 \
                else sgn(a0_dir) * floor
        else:
            # The identified steering gain has collapsed. On a real vehicle
            # that is far more likely a stuck servo, a lost linkage or a dead
            # actuator supply than a genuine property -- and answering with
            # zero steering makes it unrecoverable, because zero steering
            # produces no yaw, which is exactly the evidence that taught the
            # gain to collapse. That is a one-way trap.
            #
            # Fall back to the prior so the robot keeps steering: if the
            # actuator is alive the resulting yaw re-teaches the real gain,
            # and if it is dead nothing is lost.
            den = self.prior_a0 if abs(self.prior_a0) > p.den_min else 1.0
            if not self.steering_fault:
                self.get_fault_reset()
            self.steering_fault = True
        us = clamp(knet / den, -1.0, 1.0)
        # Full steering authority at standstill -- and the THROTTLE waits
        # for it (below). A clamp to 0.45 of lock until rolling used to sit
        # here, from the days the integrator was the stiction prober and a
        # launch at lock lunged (released at 0.45-0.70 wire against 0.24
        # straight); the floor ride replaced that prober. What the clamp
        # cost, 09-02 23:40: every cusp leg left its stop with the wheels
        # 0.6 of the way to the planned arc and the servo still turning
        # through the wire delay, so the car ran ~0.3 m nearly straight
        # (kappa 0.35 measured against 1.5 commanded at 23:43:24), pure
        # pursuit asked 2.9 to recover, the car ran wide into the wall's
        # lethal band and RPP's collision veto ("detected collision
        # ahead", 142 times) failed 15 of the session's legs.

        # --- throttle -----------------------------------------------------
        # Learned or measured feedforward carries cruise; PI corrects tracking.
        # Launch assistance applies only before motion. Direction changes are
        # handled above as a stop followed by a new launch.
        direction = sgn(cmd_v) if abs(cmd_v) > self.stall_cmd_min else 0.0
        if direction and self._cmd_dir and direction != self._cmd_dir:
            self.iv = 0.0
        if direction:
            self._cmd_dir = direction

        err = cmd_v - v
        # The feedback gain b0 is used PRIOR-RELATIVE: bounded to half..twice
        # the declared full-throttle acceleration, a risk constant on how
        # far the learned value may scale the loop. A drifted fit dilutes
        # or triples it -- the 02:15 poisoned b0 of 6.4 cut kp's authority
        # 3x and the overspeed ran away uncorrected, while the settling
        # window's under-fit (0.7 in sim) would triple it. The same bounded
        # number is what full throttle can deliver, so the acceleration
        # demand is clamped to it (it was a typed 2.5 m/s^2).
        # The loop-gain divisor is anchored to measurement, never to the
        # junk a cold fit can be: with prior_b0 typed as 2.0 on a car
        # whose measured b0 is ~4.6, a collapsed live fit floored b0_fb
        # at 1.0 and every PI correction ran 4.6x too strong -- the wire
        # slammed 0.44/0.06 at 1 Hz and the car surged 0..0.8 m/s on a
        # 0.32 command (08-30 23:16); the same run repeated from-zero on
        # 08-31 01:08, where no anchor existed at all. See _lon_divisor.
        previous_fit_rejected = self._lon_ff_rejected_last
        lon_ok = self._lon_feedforward_trusted(sgn(cmd_v) or sgn(v), cmd_v)
        self._lon_ff_rejected_last = (not lon_ok and self.policy.use_learned_lon
                                      and self.ready_lon and self.lon_plausible())
        b0_fb = self._lon_divisor(b0, lon_ok)
        a_des = clamp(self.kp_v * err, -b0_fb, b0_fb)
        # Conditional integration (see _shaped in reset): no winding into
        # a limit the actuator is already at. During a stall the winding
        # is deliberate -- it is what escalates the wire from the
        # bootstrap floor up to a breakaway the dead band has not
        # measured yet -- but everything wound while stuck is a bid
        # against stiction. At the rolling latch it is replaced by the
        # correction needed to reconcile feedforward with measured cruise.
        # The integral path goes through the SAME gain normalisation as
        # the proportional one. It used to add wire directly, which
        # matched a_des/b0_fb only while the divisor sat at ~1: with a
        # measured divisor of ~4 the integrator was 2.5x the proportional
        # term at crossover, an extra -90 degrees of phase where the
        # design ratio ki = kp/(2.8 L) assumed proportionality -- the
        # 4-6 s hunt the bench showed even after the feedforward and the
        # divisor were both measured and right.
        if not (self._shaped and sgn(err) == self._shaped):
            self.iv = clamp(self.iv + self.ki_v * err * dt / b0_fb,
                            -p.iv_max, p.iv_max)
        # A MOVING reversal -- the command points against the car's travel
        # while it is still measurably rolling -- is braking, not a launch.
        # Everything sized for a start from rest is wrong here: the new
        # direction's Coulomb feedforward is a push, and an integrator
        # winding on err ~ -0.6 during the brake adds to it; with the
        # ~0.45 s delay the wire was still 0.29 three ticks after the car
        # had crossed zero, so the new leg peaked at 0.55 m/s median,
        # 0.90 max, on a 0.30 command (08-28 22:46, 45 such reversals).
        # Brake with the proportional term only, integrator held at zero;
        # below gate_d the launch-from-rest logic takes over as usual.
        reversing = bool(direction) and v * direction < -self.gate_d
        if reversing:
            self.iv = 0.0
        # Everything below is in WIRE units -- what the actuator actually
        # receives. The learned model is fit on the wire, so its inversion
        # yields wire directly; the dead-band map only linearizes the
        # BOOTSTRAP prior path. (Two bugs lived here: compensating the
        # model's output again drove cruise 37% over the commanded speed,
        # and flooring every output at the static breakaway stick-slipped
        # any vehicle whose cruise level sits below its breakaway.)
        if not lon_ok:
            # Not yet earned, or not a vehicle (lon_sane: collapsed or
            # wrong-signed gain, or a fit that accelerates with no
            # throttle): inverting a fit that is not physically a car is
            # worse than not having learned yet (08-28 22:19: -0.44 wire
            # of "feedforward" for a +0.25 cruise, the car never left the
            # launch floor).
            s_dir = sgn(v) if abs(v) > self.gate_d \
                else (sgn(cmd_v) or sgn(v))
            eq = self.gain_probe.eq(s_dir) if s_dir else None
            if eq is not None:
                # MEASURED bootstrap: the probe's equilibrium wire -- the
                # wire observed to HOLD a speed -- is the feedforward
                # itself, applied toward the commanded direction only
                # while actually traveling that way (the brake-only-
                # reversal principle, as everywhere). This replaces the
                # dead-band relay below: compensate()'s offset is the
                # derated STATIC breakaway, and on a vehicle whose cruise
                # wire sits below its breakaway (this one: cruise ~0.2,
                # offset ~0.18) the offset IS the surge and its removal on
                # overspeed IS the stall -- the discontinuity that carried
                # the 01:08 limit cycle even at modest loop gain.
                ud = a_des / b0_fb
                # A rejected fit must not also suppress the measured cruise
                # via an inconsistent start estimate. Ordinary bootstrap
                # retains its conservative start-based bound.
                rejected_fit = self.ready_lon and p.use_learned_lon and self.lon_plausible()
                cap_eq = 1.0 if rejected_fit else self._static_wire_cap(s_dir)
                ff = clamp(eq, 0.0, cap_eq) * s_dir
                # A moving equilibrium estimate is not a new speed request.
                # Transfer its change into integral trim to keep cruise smooth.
                if (rejected_fit and self.rolling and self._roll_since is not None
                        and self.now - self._roll_since > self.lon_bank.delay + p.tau_d
                        and self._ff_wire is not None and self._ff_wire * s_dir > 0.0
                        and not reversing):
                    self.iv = clamp(self.iv + self._ff_wire - ff, -p.iv_max, p.iv_max)
                self._ff_wire = ff if not reversing else 0.0
                if not reversing and v * s_dir >= 0.0:
                    ud += ff
            else:
                # No measurement of any kind yet: prior gain through the
                # dead-band map, as prior_a0 does for steering.
                motion = sgn(v) if abs(v) > self.gate_d else 0.0
                ud = self.deadband.compensate(a_des / b0_fb, motion)
                # no model feedforward yet: an implausible sample holds
                # the last wire (see _hold_output)
                self._ff_wire = None
        else:
            # Invert the model EXACTLY as fitted: whatever the (partly
            # arbitrary) split between b1, b2 and b3, inverting their sum
            # reproduces the equilibrium the data actually showed.
            #
            # Evaluated at the SETPOINT, not the measurement. With measured
            # v in the b2 term, the model became an undelayed feedback path
            # with gain 2*|b2|*v/b0 stacked on kp -- and a collinearity-
            # inflated b2 of +2 tripled the loop gain against ~0.6 s of
            # actuator+odometry delay: the 1 Hz surge-stall "stepping" gait.
            # At the setpoint it is pure feedforward: the equilibrium sits
            # exactly at v = cmd_v, and kp and the trim stay the only
            # feedback. Guards: sane b0 (above), and the quadratic is never
            # evaluated outside the speed range it was fitted on.
            # Coulomb direction from the measurement ONLY when the car is
            # confidently moving. At standstill v is odometry noise, and
            # sgn(noise) flapped the +-|b3|/b0 (~0.2 wire) feedforward at
            # noise rate -- the 02:04 log shows 183 sign flips in 60 s with
            # the wire shivering -0.17..+0.23 against a +0.25 command, and
            # the robot never launching. Static friction opposes the
            # INTENDED motion, so below the gate the command decides.
            s_dir = sgn(v) if abs(v) > self.gate_d else (sgn(cmd_v) or sgn(v))
            v_ff = cmd_v if self.vl_lo is None else clamp(cmd_v, self.vl_lo,
                                                          self.vl_hi)
            # Two inversions, two denominators, deliberately. The STATIC
            # part (-b1 - b2v^2 - b3)/b0 is inverted through the FITTED b0:
            # b0..b3 are collinear at one cruise speed, only their sum is
            # data-pinned, and dividing the fitted numerator by anything
            # but the fitted denominator breaks the equilibrium the data
            # actually showed (the b2-clamp lesson). The FEEDBACK part
            # a_des/b0 goes through the bounded b0_fb (above): there b0 is
            # a loop gain, not a vehicle property.
            ud = a_des / b0_fb
            # The friction part of the feedforward may not exceed the wire
            # that MEASURABLY breaks the car free (the dead-band median):
            # static friction is at least kinetic, so a fit asking more
            # wire for friction than the breakaway is the fit, not the car
            # -- b3/b0 0.46 against a 0.22 breakaway launched a 0.15 m/s
            # command to 1.3 m/s (08-30 11:23). Unjudged without evidence.
            # The whole STATIC part of the feedforward -- bias b1 and
            # Coulomb b3 together -- is capped at the breakaway estimate
            # (or the launch floor plus margin, before any dead-band
            # evidence exists): the wire that holds a speed cannot exceed
            # the wire that measurably breaks the car free, whatever the
            # split of a junk fit says. b3 alone was capped and a junk
            # b1 (+0.09 over b0 0.63) leaked 0.14 wire through the same
            # hole (08-31 bench, the 0.58 m/s reversal).
            static = -(b1 + b3 * s_dir) / b0
            cap_w = self._static_wire_cap(s_dir)
            # Clamp the SUM: separately clipping collinear static and drag
            # terms can turn a correct positive equilibrium into braking.
            drag = -b2 * v_ff * abs(v_ff) / b0
            cap_ff = cap_w + max(0.0, drag * s_dir)
            ff = clamp(static + drag, -cap_ff, cap_ff)
            # Returning from measured cruise to the fit must be as smooth as
            # rejecting it. Transfer the source change into bounded PI trim;
            # never carry that trim across a launch or direction reversal.
            if (previous_fit_rejected and self.rolling and self._roll_since is not None
                    and self.now - self._roll_since > self.lon_bank.delay + p.tau_d
                    and self._ff_wire is not None and self._ff_wire * s_dir > 0.0
                    and not reversing):
                self.iv = clamp(self.iv + self._ff_wire - ff, -p.iv_max, p.iv_max)
            self._ff_wire = clamp(ff, -1.0, 1.0) if not reversing else 0.0
            if not reversing and v * s_dir >= 0.0:
                # ...and none of it while the car still rolls AGAINST
                # the command at all: braking needs no feedforward (the
                # brake-only-reversal principle applied to the reversal's
                # tail -- at half the gate it still landed 0.25 wire on a
                # car rolling the other way at 0.14 m/s).
                ud += ff
        # Gravity feedforward: always, whatever the direction of travel.
        gff = self.gravity_wire()
        ud += gff
        if p.enable_dither and self.dither > 0.0:
            ud += self.dither * math.sin(2.0 * math.pi * 0.7 * self.now)
        raw = ud + self.iv
        ud = clamp(raw, -1.0, 1.0)
        self._clip = sgn(raw - ud)
        self._floor = 0.0
        self._floor_dir = 0.0
        self._cap = 0.0
        self._floor_pinned = False
        # Wheels first, then throttle. From rest the servo turns while the
        # car sits -- free, the car is stopped at every cusp anyway -- and
        # the throttle is released once the modeled servo (qs: the applied
        # wire through tau_s) is within the planner's margin band of its
        # command. That band is the slack between the planned arc and the
        # lock, the only slack the follower has, so a launch inside it
        # starts on the arc. A dead servo cannot deadlock this: qs models
        # the wire, not the servo's answer.
        self._steer_wait = (bool(direction) and not self.rolling
                            and abs(us - self.qs) > self.steer_wait_tol)
        if self._steer_wait:
            self.iv = 0.0
            return us, gff
        if direction and self.rolling and self.now < self._post_latch_until \
                and err * direction > 0.0:
            # post-breakaway: hold near the launch wire for one delay
            raw_band = self.deadband.raw(direction)
            base = raw_band if raw_band is not None else p.launch_floor
            self._cap = min(1.0, base + p.launch_cap_margin + max(0.0, gff * direction))
            self._floor_dir = direction
        if direction and not self.rolling and err * direction > 0.0:
            # Not rolling yet, motion is wanted AND the PI agrees it should
            # speed up that way (the last condition keeps this from ever
            # turning a brake into throttle): the wire goes straight to the
            # LEARNED median breakaway -- applied only until the wheels
            # turn, so it cannot over-floor a cruise. Until there is
            # evidence, launch_floor is the bootstrap, as prior_a0 is for
            # the envelope -- capped, from the first measured start on, by
            # the lowest breakaway seen (Policy.launch_floor).
            w = self.deadband._win(direction)
            if w.confirmed:
                # a slow-start median is the real measurement: the wire
                # goes straight to it
                floor = w.value
            elif self.deadband.value(direction) > 0.0:
                # only fast-start upper bounds: they read HIGH by
                # definition (the wire was already past the band), so the
                # floor takes the derated value -- flooring at min(upper)
                # raised a reverse launch's peak from 0.42 to 0.58 on the
                # bench (08-31)
                floor = self.deadband.value(direction)
            else:
                floor = p.launch_floor
                seen = self.deadband.lowest(direction)
                if seen is not None:
                    floor = min(floor, p.deadband_trust * seen)
            eq = self.gain_probe.eq(direction)
            recent = self.deadband.recent(direction) if eq is not None else None
            if recent is not None:
                # The creeping start below assumes the breakaway sits just
                # above the cruise wire. The surface under the wheels is
                # the last few starts, not the long median: on 09-11 grass
                # the median still said 0.33 wire while every start needed
                # 0.6-0.8, and the launch crept from the indoor cruise wire
                # at 0.1/s, losing each leg to Nav2's stuck timer. Start
                # from the DERATED recent breakaway (it cannot move the car
                # on a floor that has just become easier, and a fast start
                # there lowers it again within a few starts) but never
                # below the cruise wire, never above the applied-offset bound.
                floor = min(max(p.deadband_trust * recent, eq), p.deadband_max)
            elif eq is not None:
                # With a measured cruise wire, launch by CREEPING from it:
                # the floor starts at the wire known to hold a cruise and
                # the integrator (plus the cap's stuck-time ramp) covers
                # the rest, so the car unsticks at its TRUE breakaway
                # instead of at a median that reads high by the slew past
                # it. The in-flight surplus during the sensing delay is
                # what sizes the launch overshoot: on the bench, flooring
                # at the 0.31 median with true breakaway 0.26 peaked
                # 0.5-0.8 on a 0.30 command. A creeping start is also a
                # SLOW start, so it feeds the dead band its honest median.
                floor = min(floor, eq)
            if floor > 0.0:
                # Stall escalation belongs to the FLOOR, not the
                # integrator (whose rate is now gain-normalised and far
                # too slow to double as a stiction probe): the floor
                # itself rides launch_cap_rate per second stuck, so a
                # creeping start crosses from the cruise wire to the true
                # breakaway in under a second while the wire at the
                # moment of unstick stays minimal.
                stuck = (self.now - self._stall_since
                         if self._stall_since is not None else 0.0)
                # The ride starts only after the floor has been given one
                # full sensing round-trip (transport delay + actuator
                # constant) to produce motion: a correct floor unsticks
                # the car before any ride is added, so the dead-band
                # sample it leaves is the floor itself. Riding from the
                # first stuck tick RATCHETED the breakaway median -- every
                # start's sample included the ride, feeding a higher
                # median, feeding a higher floor (bench: 0.31 -> 0.37
                # over five starts).
                stuck = max(0.0, stuck - (self.lon_bank.delay + p.tau_d))
                # The ride's ceiling is the same escalation authority the
                # integrator used to hold (base floor + iv_max of extra
                # wire): enough to unstick every surface this class of
                # vehicle has, bounded so a wall is not ground into at
                # full throttle. Hitting the ceiling with still no motion
                # is what the blocked reflex now detects (it used to
                # watch the integrator pin, but the integrator is
                # gain-normalised trim now, not the stall prober).
                ceiling = p.launch_effort_limit or min(1.0, floor + p.iv_max)
                floor = min(floor, ceiling)
                # The ride rate stays the slow risk constant: a breakaway
                # sample reads high by ride rate x detection latency, so a
                # faster ride would ratchet the learned band (a 0.39 plant
                # read 0.51 on the bench with a rate sized to the gap). A
                # harder surface is met by a higher floor (recent starts)
                # and a navigation stuck window sized from launch time.
                floor = min(ceiling, floor + p.launch_cap_rate * stuck)
                self._floor_pinned = floor >= ceiling - 1e-9
                # The floor is flat-ground breakaway; gravity rides on top.
                uphill = gff * direction
                floor_eff = floor + uphill
                ud = direction * max(ud * direction, floor_eff)
                self._floor, self._floor_dir = max(floor_eff, 0.0), direction
                self._cap = min(1.0, min(p.launch_effort_limit or 1.0,
                                         floor + p.launch_cap_margin)
                                + max(0.0, uphill))

        # A zero speed command means stop, not "servo to zero speed".
        if cmd_v == 0.0 and cmd_w == 0.0:
            self.iv = 0.0
            # the steering trim is NOT zeroed: it is per cell and persists
            # (see reset)
            return 0.0, 0.0
        return us, ud

    def get_fault_reset(self):
        """Entering a steering fault: re-open the lateral covariance.

        The collapsed gain was learned from thousands of consistent samples,
        so the estimator is confident and slow. If the actuator comes back,
        that confidence is exactly what would keep the model wrong.
        """
        self.lat_bank.inflate(self.policy.p0)

    def _reflex(self, us, ud, v, cmd_v, t, dt):
        """Blocked detection. No probe, no escalation, no measurement.

        "Stalled" is reported for diagnostics when motion is asked for and
        the latch says nothing is moving. If that persists with the
        integrator pinned at its limit, the robot is against something:
        output zero for a while rather than grind, then let it try again.
        """
        p = self.policy
        moving = self.rolling
        want = abs(cmd_v) > self.stall_cmd_min

        if self._blocked_until is not None:
            if self._blocked_until <= t or not want:
                self._blocked_until = None
                self.blocked = False
            if self.blocked:
                # Hard stop: bypass the slew so the Pico sees zero NOW, and
                # hold the integrator so it does not wind up against a
                # forced-zero output while blocked.
                self.prev_ud = 0.0
                self.iv = 0.0
                self._floor = 0.0
                self._cap = 0.0
                return us, 0.0, True

        if self._steer_wait or self._reversal_target:
            # A steering wait or controlled reversal is intentional, not a
            # stall. Preserve the reversal brake while pausing stall clocks.
            self._stall_since = None
            self._capped_since = None
            return us, ud if self._reversal_target else 0.0, False

        if want and not moving:
            if self._stall_since is None:
                self._stall_since = t
            stalled = t - self._stall_since > p.stall_time
            pinned = self._floor_pinned \
                or abs(self.iv) >= p.iv_max - 1e-9
            if stalled and pinned:
                if self._capped_since is None:
                    self._capped_since = t
                elif t - self._capped_since > p.blocked_after:
                    self._failures += 1
                    hold = p.blocked_hold \
                        if self._failures >= p.blocked_retries \
                        else p.blocked_release
                    self.blocked = True
                    self._blocked_until = t + hold
                    self._stall_since = None
                    self._capped_since = None
                    self.iv = 0.0
                    self.prev_ud = 0.0
                    self._floor = 0.0
                    self._cap = 0.0
                    return us, 0.0, True
            return us, ud, stalled
        if moving:
            self._failures = 0
        self._stall_since = None
        self._capped_since = None
        return us, ud, False

    # -- output ------------------------------------------------------------

