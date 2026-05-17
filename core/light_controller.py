from __future__ import annotations


class LightController:
    def __init__(self, host="192.168.1.41", port=21600, *, client=None):
        if client is None:
            from pythonosc import udp_client

            client = udp_client.SimpleUDPClient(host, port)
        self.client = client

    def send_pan(self, value: float) -> None:
        self.client.send_message("/fixture/MH8/overrides/panAngle", value)

    def send_tilt(self, value: float) -> None:
        self.client.send_message("/fixture/MH8/overrides/tiltAngle", value)
