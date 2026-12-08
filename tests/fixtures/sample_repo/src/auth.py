"""Authentication helpers for the sample service."""

import hashlib
import os

TOKEN_TTL_SECONDS = 3600
SECRET_HEADER = "X-Auth-Token"


def hash_password(password: str, salt: str) -> str:
    """Return a salted SHA-256 digest of the password."""
    return hashlib.sha256((salt + password).encode()).hexdigest()


class SessionStore:
    """Keeps active sessions in memory."""

    def __init__(self):
        self.sessions = {}

    def create(self, user_id: str) -> str:
        token = os.urandom(16).hex()
        self.sessions[token] = user_id
        return token

    def revoke(self, token: str) -> None:
        if token in self.sessions:
            del self.sessions[token]


@app.route("/login", methods=["POST"])
def login(request):
    user = request.json.get("user")
    if not user:
        return {"error": "missing user"}, 400
    return {"token": SessionStore().create(user)}
