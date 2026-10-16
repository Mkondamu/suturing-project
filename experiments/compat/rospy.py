"""Tiny stand-in for ROS 1's `rospy`, only for running the authors' old SRC client on ROS 2.

The old client uses rospy for three things: wall-clock time, a loop rate, and an optional
joint-error subscriber that SurgicAI never uses. Everything else in rospy is deliberately absent,
so any other use fails loudly instead of silently doing nothing.
"""
import time


class _Stamp:
    def __init__(self, t):
        self._t = t

    def to_sec(self):
        return self._t


class Time:
    @staticmethod
    def now():
        return _Stamp(time.time())


class Rate:
    def __init__(self, hz):
        self._dt = 1.0 / hz

    def sleep(self):
        time.sleep(self._dt)


def is_shutdown():
    return False


def Subscriber(*args, **kwargs):  # the joint-error model subscriber is not needed here
    return None


def init_node(*args, **kwargs):
    pass
