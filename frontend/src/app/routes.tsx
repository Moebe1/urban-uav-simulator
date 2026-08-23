import { NavLink } from 'react-router-dom'
import { AblationView } from '../features/ablation/AblationView'
import { AnalyticsView } from '../features/analytics/AnalyticsView'
import { MissionOverview } from '../features/overview/MissionOverview'
import { ReplayView } from '../features/replay/ReplayView'

export function OverviewRoute() {
  return <MissionOverview />
}

export function ReplayRoute() {
  return <ReplayView />
}

export function AnalyticsRoute() {
  return <AnalyticsView />
}

export function AblationsRoute() {
  return <AblationView />
}

export function Navigation() {
  return <nav aria-label="Simulator sections">
    <NavLink to="/" end>Overview</NavLink>
    <NavLink to="/replay">Replay</NavLink>
    <NavLink to="/analytics">Analytics</NavLink>
    <NavLink to="/ablations">Ablations</NavLink>
  </nav>
}
