const express = require("express");
const router = express.Router();

router.get("/health", (req, res) => res.json({ ok: true }));

class RateLimiter {
  constructor(limit) {
    this.limit = limit;
  }
  allow(key) {
    return key && this.limit > 0;
  }
}

module.exports = { router, RateLimiter };
