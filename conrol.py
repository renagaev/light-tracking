from core.light_controller import LightController

_controller = LightController()


def send(value):
    _controller.send_pan(value)
