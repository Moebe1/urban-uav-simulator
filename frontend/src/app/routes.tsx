import { type ReactNode } from 'react'
import { NavLink } from 'react-router-dom'
import { MissionOverview } from '../features/overview/MissionOverview'
import { ReplayView } from '../features/replay/ReplayView'

export function OverviewRoute() {
  return <MissionOverview />
}

export function ReplayRoute() {
  return <ReplayView />
}

export function PlaceholderRoute({ title, children }: { title: string; children: ReactNode }) {
  return <section className="placeholder" aria-labelledby="placeholder-title">
    <p className="eyebrow">Planned view</p>
    <h1 id="placeholder-title">{title}</h1>
    <p>{children}</p>
  </section>
}

export function Navigation() {
  return <nav aria-label="Simulator sections">
    <NavLink to="/" end>Overview</NavLink>
    <NavLink to="/replay">Replay</NavLink>
    <NavLink to="/analytics">Analytics</NavLink>
    <NavLink to="/ablations">Ablations</NavLink>
  </nav>
}
