const DEFAULT_MAX_ENTRIES = 100
const DEFAULT_TTL_MS = 5 * 60 * 1000

export class PredictionCache {
  constructor({
    maxEntries = DEFAULT_MAX_ENTRIES,
    ttlMs = DEFAULT_TTL_MS,
  } = {}) {
    this.maxEntries = Math.max(1, maxEntries)
    this.ttlMs = Math.max(0, ttlMs)
    this.entries = new Map()
    this.inFlight = new Map()
    this.hits = 0
    this.misses = 0
    this.evictions = 0
  }

  createKey(payload) {
    return JSON.stringify({
      latitude: Number(payload.latitude),
      longitude: Number(payload.longitude),
      magnitude: Number(payload.magnitude),
      mag_type: String(payload.mag_type).trim().toLowerCase(),
    })
  }

  get(key) {
    const entry = this.entries.get(key)

    if (!entry) {
      this.misses += 1
      return null
    }

    if (Date.now() >= entry.expiresAt) {
      this.entries.delete(key)
      this.misses += 1
      return null
    }

    this.entries.delete(key)
    this.entries.set(key, entry)
    this.hits += 1

    return entry.value
  }

  set(key, value) {
    if (this.ttlMs === 0) return

    this.entries.delete(key)
    this.entries.set(key, {
      value,
      expiresAt: Date.now() + this.ttlMs,
    })

    while (this.entries.size > this.maxEntries) {
      const oldestKey = this.entries.keys().next().value
      this.entries.delete(oldestKey)
      this.evictions += 1
    }
  }

  async remember(key, loader) {
    const cached = this.get(key)

    if (cached !== null) {
      return { value: cached, cacheHit: true }
    }

    if (this.inFlight.has(key)) {
      const value = await this.inFlight.get(key)
      return { value, cacheHit: false, sharedRequest: true }
    }

    const promise = Promise.resolve().then(loader)
    this.inFlight.set(key, promise)

    try {
      const value = await promise
      this.set(key, value)
      return { value, cacheHit: false, sharedRequest: false }
    } finally {
      if (this.inFlight.get(key) === promise) {
        this.inFlight.delete(key)
      }
    }
  }

  clear() {
    this.entries.clear()
  }

  getStats() {
    const now = Date.now()

    for (const [key, entry] of this.entries) {
      if (now >= entry.expiresAt) {
        this.entries.delete(key)
      }
    }

    return {
      entries: this.entries.size,
      maxEntries: this.maxEntries,
      ttlMs: this.ttlMs,
      inFlight: this.inFlight.size,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
    }
  }
}

export const predictionCache = new PredictionCache()
