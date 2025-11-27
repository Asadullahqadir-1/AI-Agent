import React, { useEffect, useState } from 'react'
import api from './api'
import './styles.css'

export default function App() {
  const [health, setHealth] = useState(null)
  const [models, setModels] = useState({ local_models: [], available_models: [] })
  const [selectedModel, setSelectedModel] = useState('')
  const [prompt, setPrompt] = useState('Hello, how are you?')
  const [output, setOutput] = useState('')
  const [downloadName, setDownloadName] = useState('DialoGPT-medium')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    fetchHealth()
    fetchModels()
  }, [])

  async function fetchHealth() {
    try {
      const res = await api.get('/health')
      setHealth(res.data.status)
    } catch (e) {
      setHealth('down')
    }
  }

  async function fetchModels() {
    try {
      const res = await api.get('/models')
      setModels(res.data)
      if (res.data.local_models.length > 0) setSelectedModel(res.data.local_models[0])
    } catch (e) {
      console.error(e)
    }
  }

  async function downloadModel() {
    setLoading(true)
    try {
      await api.post(`/models/download?name=${encodeURIComponent(downloadName)}`)
      await fetchModels()
      alert('Download requested (check server logs for progress).')
    } catch (e) {
      alert('Download failed: ' + (e.response?.data?.detail || e.message))
    }
    setLoading(false)
  }

  async function loadModel() {
    if (!selectedModel) return alert('Select a local model to load')
    setLoading(true)
    try {
      await api.post(`/models/load?name=${encodeURIComponent(selectedModel)}`)
      alert('Model load requested')
    } catch (e) {
      alert('Load failed: ' + (e.response?.data?.detail || e.message))
    }
    setLoading(false)
  }

  async function runInfer() {
    if (!selectedModel) return alert('Select a model first')
    setLoading(true)
    try {
      const res = await api.post('/infer', { model_name: selectedModel, prompt, max_tokens: 64 })
      setOutput(res.data.output)
    } catch (e) {
      alert('Inference failed: ' + (e.response?.data?.detail || e.message))
    }
    setLoading(false)
  }

  async function startDialer() {
    try {
      const res = await api.post(`/dialer/start?phone_number=${encodeURIComponent('+1234567890')}`)
      alert('Dialer started: ' + res.data.call_id)
    } catch (e) {
      alert('Dialer start failed: ' + (e.response?.data?.detail || e.message))
    }
  }

  return (
    <div className="container">
      <h1>Junaya Frontend (Dev)</h1>
      <section className="card">
        <h2>Server</h2>
        <p>Health: <strong>{health || 'unknown'}</strong></p>
        <button onClick={fetchHealth}>Refresh Health</button>
        <button onClick={() => window.open('http://127.0.0.1:8000/docs', '_blank')}>Open API Docs</button>
      </section>

      <section className="card">
        <h2>Models</h2>
        <div className="row">
          <div className="col">
            <h3>Local Models</h3>
            <select value={selectedModel} onChange={e => setSelectedModel(e.target.value)}>
              <option value="">-- select --</option>
              {models.local_models.map(m => <option key={m} value={m}>{m}</option>)}
            </select>
            <div className="actions">
              <button onClick={loadModel} disabled={loading}>Load Model</button>
            </div>
          </div>
          <div className="col">
            <h3>Available</h3>
            <select value={downloadName} onChange={e => setDownloadName(e.target.value)}>
              {models.available_models.map(m => <option key={m} value={m}>{m}</option>)}
            </select>
            <div className="actions">
              <button onClick={downloadModel} disabled={loading}>Download</button>
            </div>
          </div>
        </div>
      </section>

      <section className="card">
        <h2>Inference</h2>
        <div>
          <textarea value={prompt} onChange={e => setPrompt(e.target.value)} rows={4} />
        </div>
        <div className="actions">
          <button onClick={runInfer} disabled={loading}>Run Inference</button>
          <button onClick={startDialer}>Start Dialer (sim)</button>
        </div>
        <pre className="output">{output}</pre>
      </section>

      <footer style={{marginTop:20}}>Junaya Frontend — development UI</footer>
    </div>
  )
}
