import { Component, lazy, Suspense, type ReactNode } from 'react'
import { Link, NavLink, Route, Routes } from 'react-router-dom'
import Board from './pages/Board'

const TopicPage = lazy(() => import('./pages/TopicPage'))
const Lab = lazy(() => import('./pages/Lab'))
import { doneCount, useStore } from './store'

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  render() {
    if (this.state.err) return (
      <div className="page-title">
        <h1>This view hit an error</h1>
        <p>{this.state.err.message}. Go back to the board and open the topic again; your progress is saved.</p>
        <p><a className="btn" href="#/" onClick={() => this.setState({ err: null })}>Back to the board</a></p>
      </div>
    )
    return this.props.children
  }
}

export default function App() {
  const progress = useStore(s => s.progress)
  return (
    <>
      <header className="topbar">
        <Link to="/" className="wordmark" aria-label="ML Visualized home">
          <span className="wordmark-glyph" aria-hidden="true"><i /><i /><i /><i /></span>
          ML Visualized
        </Link>
        <nav className="topnav" aria-label="Main">
          <NavLink to="/" end>Board</NavLink>
          <NavLink to="/lab">Problem Lab</NavLink>
        </nav>
        <span className="topbar-progress"><b>{doneCount(progress)}</b><span className="long"> of 85 squares finished</span><span className="short">/85 done</span></span>
      </header>
      <main>
        <Boundary>
          <Suspense fallback={<div className="loading-bar" style={{ marginTop: 24 }} aria-label="Loading" />}>
          <Routes>
            <Route path="/" element={<Board />} />
            <Route path="/t/:code" element={<TopicPage />} />
            <Route path="/lab" element={<Lab />} />
            <Route path="*" element={<div className="page-title"><h1>No square here</h1><p><Link className="btn" to="/">Back to the board</Link></p></div>} />
          </Routes>
          </Suspense>
        </Boundary>
      </main>
    </>
  )
}
