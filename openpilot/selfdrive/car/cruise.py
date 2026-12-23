import math
import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.structs import car
from openpilot.common.constants import CV


# WARNING: this value was determined based on the model's training distribution,
#          model predictions above this speed can be unpredictable
# V_CRUISE's are in kph
V_CRUISE_MIN = 8
V_CRUISE_MAX = 145
V_CRUISE_UNSET = 255
V_CRUISE_INITIAL = 40
IMPERIAL_INCREMENT = round(CV.MPH_TO_KPH, 1)  # round here to avoid rounding errors incrementing set speed

# Following the speed limit the car reads from road signs and its navigation map (fork only).
# A limit must be shown without a break for this long before the set speed follows it. Raising it waits longer:
# a 75 mph limit shown for 2.8 s on a 55 mph road (a motorway crossing overhead) was seen on the 2025 Kia Carnival.
SPEED_LIMIT_HOLD_UP = 4.0    # s
SPEED_LIMIT_HOLD_DOWN = 1.0  # s
# A drop bigger than this is held as long as a raise: once it is applied, going back up is a raise too big to follow,
# so one misread sign would leave the car slow until the driver notices.
SPEED_LIMIT_BIG_DROP = 35.   # km/h, a 20 mph step still follows quickly
# The limit comes from one source with nothing to check it against, so the set speed is never raised by more than
# this on its own (a 15 mph step passes). A bigger raise, like joining a motorway, is left to the driver.
SPEED_LIMIT_MAX_RAISE = 25.  # km/h
SPEED_LIMIT_BLANK = 5.0      # s, the display can go blank for a moment inside one zone

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type
CRUISE_LONG_PRESS = 50
CRUISE_NEAREST_FUNC = {
  ButtonType.accelCruise: math.ceil,
  ButtonType.decelCruise: math.floor,
}
CRUISE_INTERVAL_SIGN = {
  ButtonType.accelCruise: +1,
  ButtonType.decelCruise: -1,
}


class VCruiseHelper:
  def __init__(self, CP):
    self.CP = CP
    self.v_cruise_kph = V_CRUISE_UNSET
    self.v_cruise_cluster_kph = V_CRUISE_UNSET
    self.v_cruise_kph_last = 0
    self.button_timers = {ButtonType.decelCruise: 0, ButtonType.accelCruise: 0}
    self.button_change_states = {btn: {"standstill": False, "enabled": False} for btn in self.button_timers}

    self.speed_limit_assist = False       # the SpeedLimitAssist param
    self.speed_limit_assist_prev = False
    self.speed_limit = 0.                 # m/s, the limit the car shows now. 0: none
    self.speed_limit_frames = 0           # how long it has been shown without a break
    self.speed_limit_last = 0.            # the last limit shown
    self.speed_limit_blank_frames = 0     # how long none has been shown
    self.speed_limit_applied = 0.         # the limit the set speed was last chosen under

  @property
  def v_cruise_initialized(self):
    return self.v_cruise_kph != V_CRUISE_UNSET

  def update_v_cruise(self, CS, enabled, is_metric):
    self.v_cruise_kph_last = self.v_cruise_kph

    if CS.cruiseState.available:
      if not self.CP.pcmCruise:
        # if stock cruise is completely disabled, then we can use our own set speed logic
        self._update_v_cruise_non_pcm(CS, enabled, is_metric)
        self.v_cruise_cluster_kph = self.v_cruise_kph
        self.update_button_timers(CS, enabled)
      else:
        self.v_cruise_kph = CS.cruiseState.speed * CV.MS_TO_KPH
        self.v_cruise_cluster_kph = CS.cruiseState.speedCluster * CV.MS_TO_KPH
        if CS.cruiseState.speed == 0:
          self.v_cruise_kph = V_CRUISE_UNSET
          self.v_cruise_cluster_kph = V_CRUISE_UNSET
        elif CS.cruiseState.speed == -1:
          self.v_cruise_kph = -1
          self.v_cruise_cluster_kph = -1
    else:
      self.v_cruise_kph = V_CRUISE_UNSET
      self.v_cruise_cluster_kph = V_CRUISE_UNSET

  def _update_v_cruise_non_pcm(self, CS, enabled, is_metric):
    # handle button presses. TODO: this should be in state_control, but a decelCruise press
    # would have the effect of both enabling and changing speed is checked after the state transition
    if not enabled:
      return

    long_press = False
    button_type = None

    v_cruise_delta = 1. if is_metric else IMPERIAL_INCREMENT

    for b in CS.buttonEvents:
      if b.type.raw in self.button_timers and not b.pressed:
        if self.button_timers[b.type.raw] > CRUISE_LONG_PRESS:
          return  # end long press
        button_type = b.type.raw
        break
    else:
      for k, timer in self.button_timers.items():
        if timer and timer % CRUISE_LONG_PRESS == 0:
          button_type = k
          long_press = True
          break

    if button_type is None:
      return

    # Don't adjust speed when pressing resume to exit standstill
    cruise_standstill = self.button_change_states[button_type]["standstill"] or CS.cruiseState.standstill
    if button_type == ButtonType.accelCruise and cruise_standstill:
      return

    # Don't adjust speed if we've enabled since the button was depressed (some ports enable on rising edge)
    if not self.button_change_states[button_type]["enabled"]:
      return

    v_cruise_delta = v_cruise_delta * (5 if long_press else 1)
    if long_press and self.v_cruise_kph % v_cruise_delta != 0:  # partial interval
      self.v_cruise_kph = CRUISE_NEAREST_FUNC[button_type](self.v_cruise_kph / v_cruise_delta) * v_cruise_delta
    else:
      self.v_cruise_kph += v_cruise_delta * CRUISE_INTERVAL_SIGN[button_type]

    # If set is pressed while overriding, clip cruise speed to minimum of vEgo
    if CS.gasPressed and button_type in (ButtonType.decelCruise, ButtonType.setCruise):
      self.v_cruise_kph = max(self.v_cruise_kph, CS.vEgo * CV.MS_TO_KPH)

    self.v_cruise_kph = np.clip(round(self.v_cruise_kph, 1), V_CRUISE_MIN, V_CRUISE_MAX)

    # the driver chose this speed with the current limit in view: keep it until the limit changes
    if self._speed_limit_in_view() > 0.:
      self.speed_limit_applied = self._speed_limit_in_view()

  def _speed_limit_in_view(self) -> float:
    if self.speed_limit > 0. or self.speed_limit_blank_frames * DT_CTRL >= SPEED_LIMIT_BLANK:
      return self.speed_limit
    return self.speed_limit_last

  def update_speed_limit(self, enabled, speed_limit: float, speed_limit_target: float) -> None:
    """Move the set speed to `speed_limit_target` (the limit plus the driver's offset, m/s) when the car shows a
    different speed limit than the one the set speed was last chosen under. The driver's own changes to the set
    speed stay until the limit changes again. Call after initialize_v_cruise."""
    if abs(speed_limit - self.speed_limit) > 0.1:
      self.speed_limit = speed_limit
      self.speed_limit_frames = 0
    self.speed_limit_frames += 1
    if self.speed_limit > 0.:
      self.speed_limit_last = self.speed_limit
      self.speed_limit_blank_frames = 0
    else:
      self.speed_limit_blank_frames += 1

    # switched on while driving: start from the limit shown now
    if self.speed_limit_assist and not self.speed_limit_assist_prev:
      self.speed_limit_applied = self._speed_limit_in_view()
    self.speed_limit_assist_prev = self.speed_limit_assist

    if not (self.speed_limit_assist and enabled and self.v_cruise_initialized) or self.CP.pcmCruise:
      return
    if self.speed_limit <= 0. or abs(self.speed_limit - self.speed_limit_applied) <= 0.1:
      return

    target_kph = float(np.clip(round(speed_limit_target * CV.MS_TO_KPH, 1), V_CRUISE_MIN, V_CRUISE_MAX))
    change_kph = target_kph - self.v_cruise_kph
    hold = SPEED_LIMIT_HOLD_UP if change_kph > 0. or change_kph < -SPEED_LIMIT_BIG_DROP else SPEED_LIMIT_HOLD_DOWN
    if self.speed_limit_frames * DT_CTRL >= hold:
      if change_kph <= SPEED_LIMIT_MAX_RAISE:
        self.v_cruise_kph = target_kph
        self.v_cruise_cluster_kph = target_kph
      self.speed_limit_applied = self.speed_limit

  def update_button_timers(self, CS, enabled):
    # increment timer for buttons still pressed
    for k in self.button_timers:
      if self.button_timers[k] > 0:
        self.button_timers[k] += 1

    for b in CS.buttonEvents:
      if b.type.raw in self.button_timers:
        # Start/end timer and store current state on change of button pressed
        self.button_timers[b.type.raw] = 1 if b.pressed else 0
        self.button_change_states[b.type.raw] = {"standstill": CS.cruiseState.standstill, "enabled": enabled}

  def initialize_v_cruise(self, CS, initial_speed: int) -> None:
    # initializing is handled by the PCM
    if self.CP.pcmCruise:
      return

    if any(b.type in (ButtonType.accelCruise, ButtonType.resumeCruise) for b in CS.buttonEvents) and self.v_cruise_initialized:
      self.v_cruise_kph = self.v_cruise_kph_last
    else:
      self.v_cruise_kph = int(round(np.clip(max(CS.vEgo * CV.MS_TO_KPH, initial_speed), V_CRUISE_INITIAL, V_CRUISE_MAX)))
      # the driver chose this speed with the current limit in view: keep it until the limit changes
      self.speed_limit_applied = self._speed_limit_in_view()

    self.v_cruise_cluster_kph = self.v_cruise_kph
