import { Link, Route, Routes } from 'react-router-dom'
import { AblationsRoute, AnalyticsRoute, Navigation, OverviewRoute, ReplayRoute } from './routes'

export function App() {
  return <div className="app-shell">
    <header className="topbar">
      <Link className="brand" to="/">UAV / evaluation instrument</Link>
      <Navigation />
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
