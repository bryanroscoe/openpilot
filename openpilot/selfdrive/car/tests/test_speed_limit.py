import pytest

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_MAX, V_CRUISE_UNSET, SPEED_LIMIT_HOLD_UP, SPEED_LIMIT_HOLD_DOWN, \
                                           SPEED_LIMIT_BLANK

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
    self.pcm_speed = 0.  # m/s, the car's own set speed with stock cruise
    self.CS_prev = car.CarState()

  def run(self, seconds=0.01, buttons=()):
    # one card step per 10 ms, in card's order
    for i in range(round(seconds * 100)):
      CS = car.CarState(vEgo=self.v_ego, buttonEvents=list(buttons) if i == 0 else [])
      CS.cruiseState.available = self.available
      CS.cruiseState.speed = self.pcm_speed
      self.helper.update_v_cruise(CS, self.enabled, False)
      if self.enabled and not self.enabled_prev:
        self.helper.initialize_v_cruise(self.CS_prev, 0)
      target = self.limit + self.offset if self.limit else 20
      self.helper.update_speed_limit(self.enabled, self.limit * CV.MPH_TO_MS, target * CV.MPH_TO_MS)
      self.enabled_prev = self.enabled
      self.CS_prev = CS

  def press(self, button, seconds=0.1):
    self.run(buttons=[ButtonEvent(type=button, pressed=True)])
    self.run(seconds)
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

  def test_short_wrong_low_limit_is_ignored(self):
    # a wrong low limit, shown as long as the wrong high one below was: applied, it could not be undone on its own,
    # since the way back up is a bigger raise than the set speed ever takes
    self.limit = 75
    self.engage(80)
    self.limit = 25
    self.run(2.8)
    assert round(self.set_mph) == 80
    self.limit = 75
    self.run(10)
    assert round(self.set_mph) == 80

    # a real one is still followed
    self.limit = 25
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(30, abs=0.05)

  def test_short_wrong_limit_is_ignored(self):
    # route 00000013 at 760 s: 55, then a wrong higher limit for 2.8 s, nothing for 25 s, then 60
    self.limit = 55
    self.engage(60)
    self.limit = 70
    self.run(2.8)
    self.limit = 0
    self.run(25)
    assert round(self.set_mph) == 60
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
    self.limit = 80
    self.engage(85)
    self.limit, self.offset = 85, 10
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.helper.v_cruise_kph == V_CRUISE_MAX

  def test_drivers_press_during_the_hold_stays(self):
    # route 0000000b at 1046 s: the limit goes up and the driver sets the speed they want before the hold ends
    self.limit = 45
    self.engage(50)
    self.limit = 55
    self.run(1)
    for _ in range(3):
      self.press(ButtonType.decelCruise)
    assert round(self.set_mph) == 47
    self.run(20)
    assert round(self.set_mph) == 47

    # the same for a long press, and for a press in the first moments of a lower limit
    self.limit = 60
    self.run(1)
    self.press(ButtonType.accelCruise, 0.6)
    assert round(self.set_mph) == 50
    self.run(20)
    assert round(self.set_mph) == 50

    self.limit = 30
    self.run(0.3)
    self.press(ButtonType.accelCruise)
    self.run(20)
    assert round(self.set_mph) == 51

    # the next limit is followed again
    self.limit = 40
    self.run(SPEED_LIMIT_HOLD_DOWN)
    assert self.set_mph == pytest.approx(45, abs=0.05)

  def test_big_raise_is_left_to_the_driver(self):
    self.limit = 45
    self.engage(50)
    self.limit = 75  # joining a motorway, or the map matched to the one alongside
    self.run(60)
    assert round(self.set_mph) == 50
    self.limit = 70
    self.run(60)
    assert round(self.set_mph) == 50

    # 15 mph on the display is the most it adds on its own
    self.limit = 60
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(65, abs=0.05)
    self.limit = 75
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(80, abs=0.05)

  def test_set_while_the_display_is_blank(self):
    # route 0000000b at 581 s: 45, nothing for 0.9 s, 45 again. Set in the gap is still set under 45
    self.limit = 45
    self.run(10)
    self.limit = 0
    self.run(0.5)
    self.engage(30)
    self.limit = 45
    self.run(30)
    assert round(self.set_mph) == 30

    # blank for longer than that, the limit that comes back is a new one
    self.setup()
    self.limit = 45
    self.run(10)
    self.limit = 0
    self.run(SPEED_LIMIT_BLANK)
    self.engage(40)
    self.limit = 45
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(50, abs=0.05)

  def test_hold_restarts_when_the_limit_drops_out(self):
    self.limit = 55
    self.engage(60)
    self.limit = 60
    self.run(SPEED_LIMIT_HOLD_UP - 0.1)
    self.limit = 0
    self.run(0.01)
    self.limit = 60
    self.run(SPEED_LIMIT_HOLD_UP - 0.02)
    assert round(self.set_mph) == 60
    self.run(0.02)
    assert self.set_mph == pytest.approx(65, abs=0.05)

  def test_resume_before_the_hold_ends(self):
    self.limit = 60
    self.engage(65)
    self.enabled = False
    self.run(5)
    self.limit = 40
    self.run(0.3)
    self.engage(50, ButtonType.accelCruise)
    assert round(self.set_mph) == 65
    self.run(SPEED_LIMIT_HOLD_DOWN - 0.3)
    assert self.set_mph == pytest.approx(45, abs=0.05)

  def test_switched_on_while_engaged(self):
    self.setup(assist=False)
    self.engage(40)
    self.limit = 45
    self.run(30)
    assert round(self.set_mph) == 40
    self.helper.speed_limit_assist = True
    self.run(30)
    assert round(self.set_mph) == 40  # starts from the limit shown when it was switched on
    self.limit = 50
    self.run(SPEED_LIMIT_HOLD_UP)
    assert self.set_mph == pytest.approx(55, abs=0.05)

  def test_off(self):
    self.setup(assist=False)
    self.limit = 60
    self.engage(65)
    self.limit = 40
    self.run(10)
    assert round(self.set_mph) == 65

  def test_stock_cruise_keeps_the_cars_set_speed(self):
    self.setup(pcm_cruise=True)
    self.pcm_speed = 65 * CV.MPH_TO_MS
    self.limit = 60
    self.enabled = True
    self.run(10)
    self.limit = 40
    for _ in range(1000):
      self.run()
      assert self.set_mph == pytest.approx(65, abs=0.05)

  def test_cruise_not_available(self):
    self.setup(available=False)
    self.limit = 60
    self.enabled = True
    self.run(10)
    self.limit = 40
    for _ in range(1000):
      self.run()
      assert self.helper.v_cruise_kph == V_CRUISE_UNSET
