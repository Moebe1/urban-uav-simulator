import { Link, Route, Routes, useSearchParams } from 'react-router-dom'
import { AblationsRoute, AnalyticsRoute, Navigation, OverviewRoute, ReplayRoute } from './routes'

export function App() {
  const [params] = useSearchParams()
  const jobId = params.get('job')
  const overviewPath = jobId ? `/?job=${encodeURIComponent(jobId)}` : '/'
  return <div className="app-shell">
    <header className="topbar">
      <Link className="brand" to={overviewPath}>UAV / evaluation instrument</Link>
      <Navigation jobId={jobId} />
    </header>
    <main className="app-main">
      <Routes>
        <Route path="/" element={<OverviewRoute />} />
        <Route path="/replay" element={<ReplayRoute />} />
        <Route path="/analytics" element={<AnalyticsRoute />} />
        <Route path="/ablations" element={<AblationsRoute />} />
      </Routes>
    </main>
  </div>
}
