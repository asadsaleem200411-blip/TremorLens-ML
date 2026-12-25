import { useCallback, useEffect, useRef, useState } from 'react'
import {
  CircleMarker,
  MapContainer,
  Popup,
  TileLayer,
} from 'react-leaflet'
import { getEarthquakeMapData } from '../services/api'

const DEFAULT_FILTERS = {
  min_magnitude: '',
  max_magnitude: '',
  min_depth: '',
  max_depth: '',
  limit: '1500',
}

function getDepthColor(depth) {
  if (depth == null || !Number.isFinite(Number(depth))) return '#94a3b8'
  if (Number(depth) < 70) return '#22c55e'
  if (Number(depth) < 300) return '#38bdf8'
  return '#f97316'
}

function getMarkerRadius(magnitude) {
  const value = Number(magnitude)
  if (!Number.isFinite(value)) return 4
  return Math.max(4, Math.min(11, 3 + value * 1.1))
}

function formatValue(value, suffix = '') {
  if (value === null || value === undefined || value === '') return 'Not available'
  const number = Number(value)
  return Number.isFinite(number) ? `${number.toFixed(2)}${suffix}` : `${value}${suffix}`
}

export default function EarthquakeMap() {
  const [filters, setFilters] = useState(DEFAULT_FILTERS)
  const [events, setEvents] = useState([])
  const [metadata, setMetadata] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const controllerRef = useRef(null)

  const loadEvents = useCallback(async (selectedFilters) => {
    controllerRef.current?.abort()

    const controller = new AbortController()
    controllerRef.current = controller

    setLoading(true)
    setError('')

    try {
      const { data } = await getEarthquakeMapData(selectedFilters, {
        signal: controller.signal,
      })

      if (!controller.signal.aborted) {
        setEvents(Array.isArray(data.events) ? data.events : [])
        setMetadata(data)
      }
    } catch (requestError) {
      if (requestError.name !== 'AbortError' && !controller.signal.aborted) {
        setError(requestError.message || 'Unable to load earthquake data.')
      }
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => loadEvents(DEFAULT_FILTERS), 0)
    return () => {
      clearTimeout(timer)
      controllerRef.current?.abort()
    }
  }, [loadEvents])

  function updateFilter(event) {
    const { name, value } = event.target
    setFilters((current) => ({ ...current, [name]: value }))
  }

  function applyFilters(event) {
    event.preventDefault()

    const selectedFilters = {}

    for (const key of [
      'min_magnitude',
      'max_magnitude',
      'min_depth',
      'max_depth',
      'limit',
    ]) {
      const value = filters[key]
      if (value !== '') selectedFilters[key] = Number(value)
    }

    if (
      selectedFilters.min_magnitude !== undefined &&
      selectedFilters.max_magnitude !== undefined &&
      selectedFilters.min_magnitude > selectedFilters.max_magnitude
    ) {
      setError('Minimum magnitude cannot exceed maximum magnitude.')
      return
    }

    if (
      selectedFilters.min_depth !== undefined &&
      selectedFilters.max_depth !== undefined &&
      selectedFilters.min_depth > selectedFilters.max_depth
    ) {
      setError('Minimum depth cannot exceed maximum depth.')
      return
    }

    loadEvents(selectedFilters)
  }

  return (
    <section className="earthquake-map-panel">
      <div className="earthquake-map-heading">
        <div>
          <p className="map-eyebrow">GLOBAL EVENT DISTRIBUTION</p>
          <h2>Earthquake Catalogue Map</h2>
          <p className="map-description">
            Explore recorded earthquake locations using the TremorLens catalogue.
          </p>
        </div>

        <div className="map-event-count">
          <strong>{events.length.toLocaleString()}</strong>
          <span>Events displayed</span>
        </div>
      </div>

      <form className="map-filter-form" onSubmit={applyFilters}>
        <label>
          Minimum magnitude
          <input
            type="number"
            name="min_magnitude"
            min="-2"
            max="10"
            step="0.1"
            value={filters.min_magnitude}
            onChange={updateFilter}
            placeholder="Any"
          />
        </label>

        <label>
          Maximum magnitude
          <input
            type="number"
            name="max_magnitude"
            min="-2"
            max="10"
            step="0.1"
            value={filters.max_magnitude}
            onChange={updateFilter}
            placeholder="Any"
          />
        </label>

        <label>
          Minimum depth (km)
          <input
            type="number"
            name="min_depth"
            min="-10"
            max="1000"
            step="1"
            value={filters.min_depth}
            onChange={updateFilter}
            placeholder="Any"
          />
        </label>

        <label>
          Maximum depth (km)
          <input
            type="number"
            name="max_depth"
            min="-10"
            max="1000"
            step="1"
            value={filters.max_depth}
            onChange={updateFilter}
            placeholder="Any"
          />
        </label>

        <label>
          Event limit
          <select name="limit" value={filters.limit} onChange={updateFilter}>
            <option value="500">500</option>
            <option value="1000">1,000</option>
            <option value="1500">1,500</option>
            <option value="3000">3,000</option>
            <option value="5000">5,000</option>
          </select>
        </label>

        <button type="submit" disabled={loading}>
          {loading ? 'Loading...' : 'Apply filters'}
        </button>
      </form>

      {error && (
        <div className="map-error" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => loadEvents(filters)}>
            Retry
          </button>
        </div>
      )}

      <div className="earthquake-map-container">
        <MapContainer
          center={[20, 0]}
          zoom={2}
          minZoom={2}
          scrollWheelZoom
          style={{ height: '480px', width: '100%' }}
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          {events.map((earthquake, index) => {
            const latitude = Number(earthquake.latitude)
            const longitude = Number(earthquake.longitude)

            if (
              !Number.isFinite(latitude) ||
              !Number.isFinite(longitude) ||
              latitude < -90 ||
              latitude > 90 ||
              longitude < -180 ||
              longitude > 180
            ) {
              return null
            }

            const color = getDepthColor(earthquake.depth_km)

            return (
              <CircleMarker
                key={`${earthquake.event_id || 'event'}-${index}`}
                center={[latitude, longitude]}
                radius={getMarkerRadius(earthquake.magnitude)}
                pathOptions={{
                  color,
                  fillColor: color,
                  fillOpacity: 0.72,
                  weight: 1,
                }}
              >
                <Popup>
                  <div className="earthquake-popup">
                    <strong>{earthquake.place || 'Recorded earthquake'}</strong>
                    <p>Magnitude: {formatValue(earthquake.magnitude)}</p>
                    <p>Depth: {formatValue(earthquake.depth_km, ' km')}</p>
                    <p>Latitude: {formatValue(latitude)}</p>
                    <p>Longitude: {formatValue(longitude)}</p>
                    <p>Time: {earthquake.event_time || 'Not available'}</p>
                    <p>Event ID: {earthquake.event_id || 'Not available'}</p>
                  </div>
                </Popup>
              </CircleMarker>
            )
          })}
        </MapContainer>

        {loading && (
          <div className="map-loading" role="status">
            Loading earthquake catalogue...
          </div>
        )}
      </div>

      <div className="map-legend">
        <span><i className="legend-dot shallow" /> Shallow: under 70 km</span>
        <span><i className="legend-dot intermediate" /> Intermediate: 70–300 km</span>
        <span><i className="legend-dot deep" /> Deep: over 300 km</span>
      </div>

      {metadata && (
        <p className="map-data-note">
          Showing {Number(metadata.returned_events || events.length).toLocaleString()}
          {' '}of {Number(metadata.matched_events || 0).toLocaleString()} matching
          catalogue events.
          {metadata.sampled ? ' Results are sampled to respect the selected event limit.' : ''}
        </p>
      )}

      <p className="map-scientific-note">
        Marker colour represents reported event depth. Marker size represents
        magnitude. These are recorded catalogue events, not model-predicted
        earthquake locations.
      </p>
    </section>
  )
}
