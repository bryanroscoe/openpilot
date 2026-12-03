import pytest

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_MAX, V_CRUISE_UNSET, SPEED_LIMIT_HOLD_UP, SPEED_LIMIT_HOLD_DOWN

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type


class TestSpeedLimit:
  def setup_method(self):
    self.setup()

  def setup(self, pcm_cruise=False, assist=True, available=True):
    self.helper = VCruiseHelper(car.CarParams(pcmCruise=pcm_cruise))
    self.helper.speed_limit_assist = assist
    self.available = available
    self.enabled = self.enabled_prev = False
    self.v_ego = 0.
    self.limit = 0   # mph, as the car shows it
    self.offset = 5  # mph, as set in the car
    self.CS_prev = car.CarState()

  def run(self, seconds=0.01, buttons=()):
    # one card step per 10 ms, in card's order
    for i in range(round(seconds * 100)):
      CS = car.CarState(vEgo=self.v_ego, buttonEvents=list(buttons) if i == 0 else [])
      CS.cruiseState.available = self.available
      self.helper.update_v_cruise(CS, self.enabled, False)
      if self.enabled and not self.enabled_prev:
        self.helper.initialize_v_cruise(self.CS_prev, 0)
      target = self.limit + self.offset if self.limit else 20
      self.helper.update_speed_limit(CS, self.enabled, self.limit * CV.MPH_TO_MS, target * CV.MPH_TO_MS)
      self.enabled_prev = self.enabled
      self.CS_prev = CS

  def press(self, button):
    self.run(buttons=[ButtonEvent(type=button, pressed=True)])
    self.run(0.1)
    self.run(buttons=[ButtonEvent(type=button, pressed=False)])

  def engage(self, mph, button=ButtonType.decelCruise):
    self.v_ego = mph * CV.MPH_TO_MS
    self.run(buttons=[ButtonEvent(type=button, pressed=True)])
    self.run(buttons=[ButtonEvent(type=button, pressed=False)])
    self.enabled = True
    self.run()

  @property
  def set_mph(self):
    return self.helper.v_cruise_kph * CV.KPH_TO_MPH

  def test_set_speed_is_the_drivers_until_the_limit_changes(self):
    self.limit = 45
    self.run(10)
    self.engage(30)
    assert round(self.set_mph) == 30
    self.run(30)
    assert round(self.set_mph) == 30

    # a new limit, above the set speed: taken after the longer hold, with the car's offset
    self.limit = 35
    self.run(SPEED_LIMIT_HOLD_UP - 0.02)
    assert round(self.set_mph) == 30
    self.run(0.02)
    assert self.set_mph == pytest.approx(40, abs=0.05)
    assert self.helper.v_cruise_cluster_kph == self.helper.v_cruise_kph

  def test_lower_limit(self):
    self.limit = 60
    self.engage(65)
    self.limit = 40
    self.run(SPEED_LIMIT_HOLD_DOWN - 0.02)
    assert round(self.set_mph) == 65
    self.run(0.02)
    assert self.set_mph == pytest.approx(45, abs=0.05)

  def test_short_wrong_limit_is_ignored(self):
    # route 00000013 at 760 s: 55, then 75 for 2.8 s, nothing for 25 s, then 60
    self.limit = 55
    self.engage(43)
    self.limit = 75
    self.run(2.8)
    self.limit = 0
    self.run(25)
    assert round(self.set_mph) == 43
    self.limit = 60
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(65, abs=0.05)

  def test_drivers_changes_stay_while_the_limit_is_the_same(self):
    self.limit = 55
    self.engage(60)
    self.press(ButtonType.accelCruise)
    self.press(ButtonType.accelCruise)
    assert round(self.set_mph) == 62
    for limit in (0, 55, 0, 55):  # the limit comes and goes
      self.limit = limit
      self.run(20)
      assert round(self.set_mph) == 62

    # and still work after a limit was taken
    self.limit = 45
    self.run(SPEED_LIMIT_HOLD_DOWN)
    assert self.set_mph == pytest.approx(50, abs=0.05)
    self.press(ButtonType.decelCruise)
    assert round(self.set_mph) == 49
    self.run(60)
    assert round(self.set_mph) == 49

  def test_first_limit_after_engaging_without_one(self):
    self.engage(30)
    self.run(10)
    assert round(self.set_mph) == 30
    self.limit = 40
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(45, abs=0.05)

  def test_resume_in_a_new_zone(self):
    self.limit = 60
    self.engage(65)
    self.enabled = False
    self.run()
    self.limit = 40
    self.run(30)
    assert round(self.set_mph) == 65  # nothing moves while disengaged
    self.engage(38, ButtonType.accelCruise)
    assert self.set_mph == pytest.approx(45, abs=0.05)

  def test_resume_in_the_same_zone(self):
    self.limit = 60
    self.engage(65)
    self.press(ButtonType.accelCruise)
    assert round(self.set_mph) == 66
    self.enabled = False
    self.run(5)
    self.engage(40, ButtonType.accelCruise)
    self.run(10)
    assert round(self.set_mph) == 66

  def test_set_speed_limits(self):
    self.limit, self.offset = 85, 15
    self.engage(60)
    self.limit = 80
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.helper.v_cruise_kph == V_CRUISE_MAX

  def test_off(self):
    for kwargs in ({"assist": False}, {"pcm_cruise": True}):
      self.setup(**kwargs)
      self.limit = 60
      self.engage(65)
      before = self.helper.v_cruise_kph
      self.limit = 40
      self.run(10)
      assert self.helper.v_cruise_kph == before

  def test_cruise_not_available(self):
    self.setup(available=False)
    self.limit = 60
    self.enabled = True
    self.run(10)
    self.limit = 40
    self.run(10)
    assert self.helper.v_cruise_kph == V_CRUISE_UNSET
