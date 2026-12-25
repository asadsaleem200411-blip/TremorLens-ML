const API_BASE_URL = (
  import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1'
).replace(/\/+$/, '')

const REQUEST_TIMEOUT_MS = 15000

async function request(endpoint, options = {}) {
  const controller = new AbortController()
  const timeoutId = setTimeout(
    () => controller.abort(),
    REQUEST_TIMEOUT_MS,
  )

  const requestId = crypto.randomUUID()

  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      ...options,
      signal: options.signal
        ? AbortSignal.any([options.signal, controller.signal])
        : controller.signal,
      headers: {
        'Content-Type': 'application/json',
        'X-Request-ID': requestId,
        ...options.headers,
      },
    })

    const data = await response.json().catch(() => ({}))

    if (!response.ok) {
      const error = new Error(
        data.detail || `Request failed with status ${response.status}`,
      )
      error.status = response.status
      error.requestId = requestId
      throw error
    }

    return {
      data,
      requestId: response.headers.get('X-Request-ID') || requestId,
      processTimeMs: response.headers.get('X-Process-Time-Ms'),
    }
  } catch (error) {
    if (error.name === 'AbortError' || error.name === 'TimeoutError') {
      throw new Error('Request timed out. Please try again.', { cause: error })
    }

    if (error.name === 'TypeError') {
      throw new Error('Unable to connect to the TremorLens API.', { cause: error })
    }

    throw error
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function predictEarthquake(payload, options = {}) {
  const result = await request('/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal: options.signal,
  })

  return result
}

export async function checkApiHealth() {
  return request('/health')
}

export async function checkApiReadiness() {
  return request('/ready')
}

export async function getCacheStats() {
  return request('/cache/stats')
}


export async function getEarthquakeMapData(filters = {}, options = {}) {
  const params = new URLSearchParams()

  for (const key of [
    'min_magnitude',
    'max_magnitude',
    'min_depth',
    'max_depth',
    'limit',
  ]) {
    const value = filters[key]

    if (value !== undefined && value !== null && value !== '') {
      params.set(key, String(value))
    }
  }

  const query = params.toString()

  return request(`/earthquakes/map${query ? `?${query}` : ''}`, {
    signal: options.signal,
  })
}