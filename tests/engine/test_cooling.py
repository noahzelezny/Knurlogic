"""engine/runtime/cooling: at or over the operator's limit a step waits
until the machine is 10 °C cooler or 2 minutes have passed; off, or under
the limit, it never waits; a reading is taken at most every few seconds."""
from knurlogic.engine.runtime import cooling as C


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _cooling(temps, limit=85.0):
    """A Cooling whose sensor reads `temps` in turn (then the last one)."""
    clock, seq = Clock(), list(temps)
    reads = []

    def read():
        reads.append(clock.t)
        return seq.pop(0) if len(seq) > 1 else seq[0]
    c = C.Cooling(read=read, limit=lambda: limit, clock=clock,
                  sleep=clock.sleep)
    return c, clock, reads


def test_off_never_reads_or_waits():
    c, clock, reads = _cooling([99.0], limit=None)
    assert c() == 0.0 and reads == [] and clock.t == 0


def test_under_the_limit_carries_on():
    c, clock, _ = _cooling([84.9])
    assert c() == 0.0 and clock.t == 0 and c.pauses == 0


def test_hot_waits_until_ten_degrees_cooler():
    c, clock, reads = _cooling([86.0, 82.0, 78.0, 75.0, 70.0])
    paused = c()
    assert paused == 3 * C.POLL_S            # 82, 78, then 75 = 85 - 10
    assert clock.t == paused and len(reads) == 4
    assert c.pauses == 1 and c.paused_s == paused


def test_a_pause_never_outlasts_its_cap():
    c, _, _ = _cooling([95.0])                # fans that cannot keep up
    assert c() == C.MAX_PAUSE_S
    assert c.pauses == 1


def test_a_reading_is_taken_at_most_every_few_seconds():
    c, clock, reads = _cooling([70.0])
    c()
    c()
    clock.t += C.CHECK_S - 0.1
    c()
    assert len(reads) == 1
    clock.t += 0.2
    c()
    assert len(reads) == 2


def test_a_sensor_that_goes_quiet_ends_the_pause():
    c, _, _ = _cooling([90.0, None])
    assert c() == C.POLL_S


def test_the_limit_is_read_from_the_saved_setting(tmp_path, monkeypatch):
    from knurlogic.tuning import preferences
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("KNURLOGIC_TEMP_LIMIT_C", raising=False)
    assert C.limit_c() is None                # off unless set
    preferences.set({"KNURLOGIC_TEMP_LIMIT_C": "80"})
    assert C.limit_c() == 80.0
    preferences.set({"KNURLOGIC_TEMP_LIMIT_C": "off"})
    assert C.limit_c() is None
