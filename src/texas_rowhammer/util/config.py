import os
import socket
from pathlib import Path

import toml
from dotenv import dotenv_values


class Config:

    def __init__(self):
        self.ROOT_PATH = Path(__file__).parent.parent.parent.parent
        self.ENV_PATH = self.ROOT_PATH / ".env"
        self.TOML_PATH = self.ROOT_PATH / "pyproject.toml"
        self.load_user()
        self.load_env()
        self.load_toml()

    def load_user(self):
        self.USERNAME = os.getlogin()
        self.HOSTNAME = socket.getfqdn()

    def load_env(self):
        self.env_all = dotenv_values(self.ENV_PATH)

    def load_toml(self):
        with open(self.TOML_PATH, "r") as f:
            toml_str = f.read()
            self.toml_all = toml.loads(toml_str)
        self.PROJECT_NAME = self.toml_all["project"]["name"]