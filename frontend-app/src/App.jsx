import { useEffect, useRef, useState } from 'react'
import {
  checkApiReadiness,
  getCacheStats,
  predictEarthquake,
} from './services/api'
import { predictionCache } from './services/cache'
import './App.css'

const initialForm = {
  latitude: '31.5204',
  longitude: '74.3587',
  magnitude: '4.5',
  mag_type: 'mb',
}

const navigation = [
  { id: 'overview', label: 'Overview', icon: '◈' },
  { id: 'estimator', label: 'Depth estimator', icon: '⌖' },
  { id: 'spatial', label: 'Spatial analysis', icon: '◎' },
  { id: 'insights', label: 'Model insights', icon: '◇' },
  { id: 'evaluation', label: 'Evaluation', icon: '▥' },
  { id: 'methodology', label: 'Methodology', icon: '⌘' },
  { id: 'monitor', label: 'System monitor', icon: '⌁' },
]

function MetricCard({ label, value, detail }) {
  return (
    <article className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      <span className="metric-detail">{detail}</span>
    </article>
  )
}

function SectionHeading({ eyebrow, title, description }) {
  return (
    <div className="section-heading">
      <span className="eyebrow">{eyebrow}</span>
      <h2>{title}</h2>
      <p>{description}</p>
    </div>
  )
}

function App() {
  const [page, setPage] = useState('overview')
  const [theme, setTheme] = useState('dark')
  const [form, setForm] = useState(initialForm)
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [apiStatus, setApiStatus] = useState('checking')
  const [backendCache, setBackendCache] = useState(null)
  const [localCache, setLocalCache] = useState(
    predictionCache.getStats(),
  )
  const controllerRef = useRef(null)

  async function refreshStatus() {
    try {
      await checkApiReadiness()
      setApiStatus('online')
    } catch {
      setApiStatus('offline')
    }

    try {
      const response = await getCacheStats()
      setBackendCache(response.data)
    } catch {
      setBackendCache(null)
    }

    setLocalCache(predictionCache.getStats())
  }

  useEffect(() => {
    const timer = window.setTimeout(refreshStatus, 0)

    return () => {
      window.clearTimeout(timer)
      controllerRef.current?.abort()
    }
  }, [])

  function navigate(nextPage) {
    setPage(nextPage)
    setError('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  function updateField(event) {
    const { name, value } = event.target
    setForm((previous) => ({ ...previous, [name]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    const payload = {
      latitude: Number(form.latitude),
      longitude: Number(form.longitude),
      magnitude: Number(form.magnitude),
      mag_type: form.mag_type.trim().toLowerCase(),
    }

    if (
      !Number.isFinite(payload.latitude) ||
      payload.latitude < -90 ||
      payload.latitude > 90
    ) {
      setError('Latitude must be between -90 and 90 degrees.')
      return
    }

    if (
      !Number.isFinite(payload.longitude) ||
      payload.longitude < -180 ||
      payload.longitude > 180
    ) {
      setError('Longitude must be between -180 and 180 degrees.')
      return
    }

    if (
      !Number.isFinite(payload.magnitude) ||
      payload.magnitude < -2 ||
      payload.magnitude > 10
    ) {
      setError('Magnitude must be between -2 and 10.')
      return
    }

    controllerRef.current?.abort()

    const controller = new AbortController()
    controllerRef.current = controller
    setLoading(true)

    try {
      const key = predictionCache.createKey(payload)

      const response = await predictionCache.remember(key, () =>
        predictEarthquake(payload, { signal: controller.signal }),
      )

      if (controller.signal.aborted) return

      const prediction = {
        ...response.value,
        cacheHit: response.cacheHit,
        sharedRequest: response.sharedRequest || false,
      }

      setResult(prediction)

      setHistory((previous) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          latitude: payload.latitude,
          longitude: payload.longitude,
          magnitude: payload.magnitude,
          mag_type: payload.mag_type,
          depth: prediction.data.predicted_depth_km,
          timestamp: new Date().toLocaleTimeString(),
        },
        ...previous,
      ].slice(0, 20))

      setLocalCache(predictionCache.getStats())
      refreshStatus()
    } catch (requestError) {
      if (!controller.signal.aborted) {
        setError(
          requestError.message || 'Prediction failed. Please try again.',
        )
      }
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setLoading(false)
      }
    }
  }

  function resetForm() {
    controllerRef.current?.abort()
    controllerRef.current = null
    setForm(initialForm)
    setResult(null)
    setError('')
    setLoading(false)
  }

  function handleHistoryItem(item) {
    setForm({
      latitude: String(item.latitude),
      longitude: String(item.longitude),
      magnitude: String(item.magnitude),
      mag_type: item.mag_type,
    })
    navigate('estimator')
  }

  function renderOverview() {
    return (
      <>
        <section className="hero-section">
          <div className="hero-copy">
            <span className="eyebrow">EARTHQUAKE INTELLIGENCE / PROJECT 02</span>
            <h1>Understanding what lies beneath.</h1>
            <p>
              A spatially aware machine-learning system investigating
              earthquake depth reliability and estimating catalogue-reported
              depth from geographic and magnitude information.
            </p>
            <div className="hero-actions">
              <button
                className="primary-button"
                onClick={() => navigate('estimator')}
              >
                Explore depth estimator <span>↗</span>
              </button>
              <button
                className="primary-button methodology-button"
                onClick={() => navigate('methodology')}
              >
                Explore methodology <span>&#8599;</span>
              </button>
            </div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="earth-ring ring-one" />
            <div className="earth-ring ring-two" />
            <div className="earth-core">
              <span>DEPTH</span>
              <strong>ML</strong>
              <span>INTELLIGENCE</span>
            </div>
            <div className="art-coordinate coordinate-one">31.52° N</div>
            <div className="art-coordinate coordinate-two">74.36° E</div>
          </div>
        </section>

        <div className="section-intro">
          <div>
            <span className="eyebrow">PLATFORM OVERVIEW</span>
            <h2>Research at a glance</h2>
          </div>
          <span className={`status-badge ${apiStatus}`}>
            <i /> API {apiStatus.toUpperCase()}
          </span>
        </div>

        <section className="metric-grid">
          <MetricCard
            label="TRAINED MODEL"
            value="Random Forest"
            detail="Experiment A · Selected pipeline"
          />
          <MetricCard
            label="TEMPORAL CV MAE"
            value="22.617 km"
            detail="Historical development validation"
          />
          <MetricCard
            label="SPATIAL CELLS"
            value="1,071"
            detail="Occupied 5° geographic cells"
          />
          <MetricCard
            label="PREDICTIONS"
            value={history.length}
            detail="Current browser session"
          />
        </section>

        <section className="content-grid overview-content">
          <article className="content-panel research-panel">
            <span className="eyebrow">THE RESEARCH PROBLEM</span>
            <h2>Reported depth deserves investigation.</h2>
            <p>
              Earthquake catalogues can contain repeated or default-like
              depth values. TremorLens investigates this reporting problem
              and builds a machine-learning estimate using spatial and
              magnitude information.
            </p>
            <div className="research-callout">
              <span className="callout-mark">!</span>
              <div>
                <strong>Scientific distinction</strong>
                <p>
                  The model estimates catalogue-reported depth. It does
                  not verify the true physical depth of an earthquake.
                </p>
              </div>
            </div>
          </article>

          <article className="content-panel">
            <span className="eyebrow">EXPLORE THE PLATFORM</span>
            <h2>Research workspace</h2>
            <div className="quick-links">
              {navigation.slice(1).map((item) => (
                <button
                  className="quick-link"
                  key={item.id}
                  onClick={() => navigate(item.id)}
                >
                  <span className="quick-icon">{item.icon}</span>
                  <span>{item.label}</span>
                  <span className="quick-arrow">↗</span>
                </button>
              ))}
            </div>
          </article>
        </section>
      </>
    )
  }

  function renderEstimator() {
    return (
      <>
        <SectionHeading
          eyebrow="INTERACTIVE RESEARCH TOOL"
          title="Earthquake depth estimator"
          description="Enter earthquake coordinates and magnitude information to request a depth estimate from the trained Random Forest pipeline."
        />

        <section className="content-grid estimator-grid">
          <article className="content-panel">
            <div className="panel-topline">
              <div>
                <span className="eyebrow">INPUT PARAMETERS</span>
                <h3>Earthquake information</h3>
              </div>
              <span className="panel-symbol">⌖</span>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="form-grid">
                <label className="field">
                  <span>Latitude <small>DEGREES</small></span>
                  <input
                    name="latitude"
                    type="number"
                    step="any"
                    min="-90"
                    max="90"
                    value={form.latitude}
                    onChange={updateField}
                    required
                  />
                  <small className="field-hint">Range: −90 to 90</small>
                </label>

                <label className="field">
                  <span>Longitude <small>DEGREES</small></span>
                  <input
                    name="longitude"
                    type="number"
                    step="any"
                    min="-180"
                    max="180"
                    value={form.longitude}
                    onChange={updateField}
                    required
                  />
                  <small className="field-hint">Range: −180 to 180</small>
                </label>

                <label className="field">
                  <span>Magnitude</span>
                  <input
                    name="magnitude"
                    type="number"
                    step="any"
                    min="-2"
                    max="10"
                    value={form.magnitude}
                    onChange={updateField}
                    required
                  />
                  <small className="field-hint">Range: −2 to 10</small>
                </label>

                <label className="field">
                  <span>Magnitude type</span>
                  <select
                    name="mag_type"
                    value={form.mag_type}
                    onChange={updateField}
                  >
                    {['mb', 'ml', 'mw', 'ms', 'md'].map((type) => (
                      <option value={type} key={type}>{type}</option>
                    ))}
                  </select>
                  <small className="field-hint">
                    Select the event magnitude scale.
                  </small>
                </label>
              </div>

              {error && (
                <div className="error-message" role="alert">
                  {error}
                </div>
              )}

              <div className="form-actions">
                <button
                  className="primary-button"
                  type="submit"
                  disabled={loading}
                >
                  {loading ? 'Estimating...' : 'Run depth estimation'}
                  {!loading && <span>↗</span>}
                </button>
                <button
                  className="secondary-button"
                  type="button"
                  onClick={resetForm}
                >
                  Reset
                </button>
              </div>
            </form>
          </article>

          <article className="content-panel result-panel">
            <span className="eyebrow">MODEL OUTPUT</span>
            <h3>Prediction result</h3>

            {loading ? (
              <div className="empty-result">
                <div className="loading-orbit" />
                <strong>Processing earthquake data</strong>
                <p>Waiting for the model response...</p>
              </div>
            ) : result ? (
              <div className="result-content">
                <span className="result-caption">ESTIMATED DEPTH</span>
                <div className="result-number">
                  {Number(result.data.predicted_depth_km).toFixed(3)}
                  <span>km</span>
                </div>
                <div className="result-divider" />
                <div className="result-meta">
                  <span>Model</span>
                  <strong>{result.data.model}</strong>
                </div>
                <div className="result-meta">
                  <span>Cache</span>
                  <strong>
                    {result.cacheHit
                      ? 'Cache hit'
                      : result.sharedRequest
                        ? 'Shared request'
                        : 'Fresh prediction'}
                  </strong>
                </div>
                <div className="result-meta">
                  <span>Request ID</span>
                  <strong className="request-id">
                    {result.data.request_id || result.requestId || 'N/A'}
                  </strong>
                </div>
              </div>
            ) : (
              <div className="empty-result">
                <div className="empty-icon">⌖</div>
                <strong>Awaiting prediction</strong>
                <p>
                  Submit earthquake information to display the model
                  estimate here.
                </p>
              </div>
            )}
          </article>
        </section>


        <section className="content-panel history-panel">
          <div className="panel-topline">
            <div>
              <span className="eyebrow">CURRENT SESSION</span>
              <h3>Recent predictions</h3>
            </div>
            <span className="history-count">{history.length} records</span>
          </div>

          {history.length === 0 ? (
            <p className="muted-copy">
              Your predictions will appear here during this browser session.
            </p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Coordinates</th>
                    <th>Magnitude</th>
                    <th>Estimated depth</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => (
                    <tr key={item.id}>
                      <td>{item.timestamp}</td>
                      <td>
                        {item.latitude}, {item.longitude}
                      </td>
                      <td>{item.magnitude} {item.mag_type}</td>
                      <td>{Number(item.depth).toFixed(3)} km</td>
                      <td>
                        <button
                          className="table-action"
                          onClick={() => handleHistoryItem(item)}
                        >
                          Reuse input
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </>
    )
  }

  function renderSpatial() {
    return (
      <>
        <SectionHeading
          eyebrow="GEOGRAPHIC GENERALIZATION"
          title="Spatial validation"
          description="Testing how the model behaves across geographic regions rather than relying only on randomly mixed observations."
        />

        <section className="metric-grid three-columns">
          <MetricCard label="VALIDATION CELLS" value="1,071" detail="Occupied 5° cells" />
          <MetricCard label="RANDOM FOREST MAE" value="40.018 km" detail="Spatial out-of-fold predictions" />
          <MetricCard label="GEOGRAPHIC KNN MAE" value="35.361 km" detail="Spatial baseline comparison" />
        </section>

        <section className="content-grid">
          <article className="content-panel">
            <span className="eyebrow">SPATIAL VALIDATION DESIGN</span>
            <h3>Geographic holdout strategy</h3>
            <p>
              The development dataset was divided using 5-degree
              geographic cells and GroupKFold validation. Events from
              held-out geographic groups were not used to train their
              corresponding fold model.
            </p>
            <div className="stat-list">
              <div><span>Geographic cell size</span><strong>5° × 5°</strong></div>
              <div><span>Occupied cells</span><strong>1,071</strong></div>
              <div><span>Validation folds</span><strong>5</strong></div>
              <div><span>Final test accessed</span><strong>No</strong></div>
            </div>
          </article>

          <article className="content-panel">
            <span className="eyebrow">IMPORTANT FINDING</span>
            <h3>Deep-event underprediction</h3>
            <p>
              The Random Forest tends to underestimate very deep
              earthquakes, particularly where deep training examples
              and nearby geographic support are limited.
            </p>
            <div className="comparison-block">
              <div>
                <span>Observed median depth</span>
                <strong>534.74 km</strong>
              </div>
              <div>
                <span>Random Forest estimated median</span>
                <strong>315.22 km</strong>
              </div>
              <div className="comparison-difference">
                <span>Difference between medians</span>
                <strong>219.52 km</strong>
              </div>
            </div>
            <p className="muted-copy">
              For events with actual depths greater than 300 km, the model?s
              median estimate is 219.52 km below the observed median.
            </p>
          </article>
        </section>

        <div className="notice-panel">
          <span>i</span>
          <p>
            Spatial performance differs from temporal cross-validation.
            These measurements are historical development-set validation
            results, not guarantees for an individual prediction.
          </p>
        </div>
      </>
    )
  }

  function renderInsights() {
    return (
      <>
        <SectionHeading
          eyebrow="MODEL INTERPRETATION"
          title="Inside the prediction model"
          description="Understand the selected machine-learning pipeline, its input features, and the scientific limits of its estimates."
        />

        <section className="content-grid">
          <article className="content-panel">
            <span className="eyebrow">SELECTED PIPELINE</span>
            <h3>Experiment A · Random Forest</h3>
            <p>
              A scikit-learn Random Forest pipeline selected using
              development-only temporal cross-validation.
            </p>
            <div className="stat-list">
              <div><span>Estimator</span><strong>Random Forest Regressor</strong></div>
              <div><span>Number of trees</span><strong>100</strong></div>
              <div><span>Maximum depth</span><strong>20</strong></div>
              <div><span>Minimum leaf samples</span><strong>4</strong></div>
              <div><span>Maximum features</span><strong>0.7</strong></div>
            </div>
          </article>

          <article className="content-panel">
            <span className="eyebrow">MODEL INPUTS</span>
            <h3>Five selected features</h3>
            <div className="feature-list">
              <div><span>01</span><strong>geo_x</strong><small>East-west position on the Earth's unit sphere</small></div>
              <div><span>02</span><strong>geo_y</strong><small>North-south position on the Earth's unit sphere</small></div>
              <div><span>03</span><strong>geo_z</strong><small>Vertical component of the unit-sphere position</small></div>
              <div><span>04</span><strong>magnitude</strong><small>Reported earthquake magnitude value</small></div>
              <div><span>05</span><strong>mag_type</strong><small>Scale used to measure earthquake magnitude</small></div>
            </div>
          </article>
        </section>

        <section className="content-panel limitation-panel">
          <span className="eyebrow">SCIENTIFIC LIMITATIONS</span>
          <h3>What the model cannot establish</h3>
          <div className="limitation-grid">
            <div>
              <strong>Not physical verification</strong>
              <p>The estimate does not confirm the actual underground earthquake depth.</p>
            </div>
            <div>
              <strong>No calibrated interval</strong>
              <p>The selected Random Forest does not provide a calibrated uncertainty interval.</p>
            </div>
            <div>
              <strong>Deep-event weakness</strong>
              <p>Very deep earthquakes can be underestimated in sparse geographic regions.</p>
            </div>
            <div>
              <strong>Catalogue dependence</strong>
              <p>The target is catalogue-reported depth and inherits its data limitations.</p>
            </div>
          </div>
        </section>
      </>
    )
  }

  function renderEvaluation() {
    return (
      <>
        <SectionHeading
          eyebrow="EXPERIMENTAL RESULTS"
          title="Model evaluation"
          description="Historical results from the project's temporal and spatial development validation. These are evaluation measurements, not live prediction confidence."
        />

        <section className="metric-grid three-columns">
          <MetricCard label="TEMPORAL CV MAE" value="22.617 km" detail="Experiment A Random Forest" />
          <MetricCard label="SPATIAL MAE" value="40.018 km" detail="Spatial out-of-fold predictions" />
          <MetricCard label="SPATIAL KNN BASELINE" value="35.361 km" detail="Geographic KNN comparison" />
        </section>

        <section className="content-grid">
          <article className="content-panel">
            <span className="eyebrow">TEMPORAL MODEL COMPARISON</span>
            <h3>Development cross-validation MAE</h3>
            <div className="bar-list">
              {[
                { name: 'Random Forest A', value: 22.617, width: 75 },
                { name: 'Gradient Boosting A', value: 29.797, width: 99 },
                { name: 'KNN A', value: 30.200, width: 100 },
              ].map((item) => (
                <div className="bar-item" key={item.name}>
                  <div className="bar-heading">
                    <span>{item.name}</span>
                    <strong>{item.value.toFixed(3)} km</strong>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${item.width}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <p className="muted-copy">
              Lower MAE indicates smaller average absolute prediction error.
            </p>
          </article>

          <article className="content-panel">
            <span className="eyebrow">UNCERTAINTY RESEARCH</span>
            <h3>Spatial conformal calibration</h3>
            <p>
              A separate spatial conformal calibration experiment
              evaluated adaptive intervals using held-out development
              partitions.
            </p>
            <div className="stat-list">
              <div><span>Adaptive coverage at 80%</span><strong>79.71%</strong></div>
              <div><span>Adaptive coverage at 90%</span><strong>89.67%</strong></div>
              <div><span>80% cutpoint</span><strong>93.692 km</strong></div>
              <div><span>90% cutpoint</span><strong>159.078 km</strong></div>
              <div><span>95% cutpoint</span><strong>230.360 km</strong></div>
            </div>
          </article>
        </section>

        <div className="notice-panel">
          <span>!</span>
          <p>
            These conformal calibration results belong to a separate
            spatial validation experiment. They are not uncertainty
            intervals for the live Random Forest predictions.
          </p>
        </div>
      </>
    )
  }

  function renderMethodology() {
    const steps = [
      ['01', 'Data acquisition', 'USGS and EMSC earthquake catalogue data.'],
      ['02', 'Data preparation', 'Quality processing, feature engineering and dataset construction.'],
      ['03', 'Temporal validation', 'Development-only TimeSeriesSplit cross-validation.'],
      ['04', 'Model tuning', 'Randomized search and parameter selection.'],
      ['05', 'Model selection', 'Experiment A Random Forest selected from development results.'],
      ['06', 'Spatial validation', 'Geographic GroupKFold and separate spatial uncertainty research.'],
      ['07', 'API deployment', 'FastAPI model loading, input validation and prediction caching.'],
    ]

    return (
      <>
        <SectionHeading
          eyebrow="RESEARCH PIPELINE"
          title="Methodology"
          description="A structured workflow from earthquake catalogue preparation to model evaluation and API-based prediction."
        />

        <section className="content-panel methodology-panel">
          {steps.map(([number, title, description]) => (
            <div className="method-step" key={number}>
              <span className="method-number">{number}</span>
              <div>
                <h3>{title}</h3>
                <p>{description}</p>
              </div>
            </div>
          ))}
        </section>

        <section className="content-grid">
          <article className="content-panel">
            <span className="eyebrow">TECHNOLOGY</span>
            <h3>Machine-learning stack</h3>
            <div className="tag-list">
              {['Python', 'NumPy', 'pandas', 'scikit-learn', 'Optuna', 'MLflow', 'FastAPI', 'React'].map((item) => (
                <span className="technology-tag" key={item}>{item}</span>
              ))}
            </div>
          </article>
          <article className="content-panel">
            <span className="eyebrow">DATA INTEGRITY</span>
            <h3>Evaluation discipline</h3>
            <p>
              Model tuning and spatial diagnostics use development data.
              The final temporal test set is kept separate from the
              development workflow.
            </p>
          </article>
        </section>
      </>
    )
  }

  function renderMonitor() {
    return (
      <>
        <SectionHeading
          eyebrow="APPLICATION OPERATIONS"
          title="System monitor"
          description="Monitor API readiness, backend cache statistics, frontend cache activity and the status of the prediction service."
        />

        <section className="metric-grid three-columns">
          <MetricCard
            label="API STATUS"
            value={apiStatus === 'online' ? 'Online' : apiStatus === 'checking' ? 'Checking' : 'Offline'}
            detail="Backend readiness endpoint"
          />
          <MetricCard
            label="BACKEND CACHE"
            value={backendCache?.entries ?? '—'}
            detail="Currently stored entries"
          />
          <MetricCard
            label="FRONTEND CACHE"
            value={localCache.entries}
            detail="Locally stored entries"
          />
        </section>

        <section className="content-grid">
          <article className="content-panel">
            <span className="eyebrow">BACKEND CACHE</span>
            <h3>Server-side statistics</h3>
            <div className="stat-list">
              <div><span>Entries</span><strong>{backendCache?.entries ?? '—'}</strong></div>
              <div><span>Maximum entries</span><strong>{backendCache?.max_entries ?? backendCache?.maxEntries ?? '—'}</strong></div>
              <div><span>Cache hits</span><strong>{backendCache?.hits ?? '—'}</strong></div>
              <div><span>Cache misses</span><strong>{backendCache?.misses ?? '—'}</strong></div>
              <div><span>Evictions</span><strong>{backendCache?.evictions ?? '—'}</strong></div>
            </div>
          </article>

          <article className="content-panel">
            <span className="eyebrow">FRONTEND CACHE</span>
            <h3>Browser-side statistics</h3>
            <div className="stat-list">
              <div><span>Entries</span><strong>{localCache.entries}</strong></div>
              <div><span>Maximum entries</span><strong>{localCache.maxEntries}</strong></div>
              <div><span>Cache hits</span><strong>{localCache.hits}</strong></div>
              <div><span>Cache misses</span><strong>{localCache.misses}</strong></div>
              <div><span>Evictions</span><strong>{localCache.evictions}</strong></div>
            </div>
          </article>
        </section>

        <button className="primary-button monitor-refresh" onClick={refreshStatus}>
          ↻ Refresh system status
        </button>
      </>
    )
  }

  const renderers = {
    overview: renderOverview,
    estimator: renderEstimator,
    spatial: renderSpatial,
    insights: renderInsights,
    evaluation: renderEvaluation,
    methodology: renderMethodology,
    monitor: renderMonitor,
  }

  return (
    <div className="app-shell" data-theme={theme}>
      <aside className="sidebar">
        <button className="brand" onClick={() => navigate('overview')}>
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 48 48" role="presentation">
              <path d="M8 10H40M24 10V38" />
              <path d="M7 30H14L19 22L24 34L29 25L33 30H41" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>TremorLens<span>ML</span></strong>
            <small>EARTHQUAKE INTELLIGENCE</small>
          </span>
        </button>

        <div className="sidebar-label">RESEARCH WORKSPACE</div>

        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map((item) => (
            <button
              className={`nav-item ${page === item.id ? 'active' : ''}`}
              key={item.id}
              onClick={() => navigate(item.id)}
              aria-current={page === item.id ? 'page' : undefined}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
              {page === item.id && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className={`status-dot ${apiStatus}`} />
            <span>MODEL SERVICE</span>
            <strong>{apiStatus === 'online' ? 'READY' : apiStatus.toUpperCase()}</strong>
          </div>
          <div className="sidebar-version">PROJECT 02 · VERSION 2.0.0</div>
          <p className="sidebar-tagline">
            <span>SPATIAL INTELLIGENCE</span>
            <strong>Earthquake Depth Estimation</strong>
          </p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Research workspace <span>/</span>{' '}
            {navigation.find((item) => item.id === page)?.label}
          </div>
          <div className="topbar-actions">
            <button
              className="theme-toggle"
              type="button"
              onClick={() => setTheme((current) => current === 'dark' ? 'light' : 'dark')}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              aria-pressed={theme === 'light'}
            >
              {theme === 'dark' ? (
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <circle cx="12" cy="12" r="3.8" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.65 17.65l1.42 1.42M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.65 6.35l1.42-1.42" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M20.2 15.2A8.5 8.5 0 0 1 8.8 3.8 8.7 8.7 0 1 0 20.2 15.2Z" />
                </svg>
              )}
            </button>
            <div className={`connection-pill ${apiStatus}`}>
              <span className="status-dot" />
              API {apiStatus.toUpperCase()}
            </div>
          </div>
        </header>

        <div className="page-content" key={page}>
          {renderers[page]()}
        </div>

        <footer className="footer">
          <span>TREMORLENS ML · PROJECT 02</span>
          <span>Research system · Estimates are not verified physical depths.</span>
        </footer>
      </main>
    </div>
  )
}

export default App
