import React, { useState, useEffect, useRef } from 'react'
import { Activity, LayoutDashboard, History, Trash2, UploadCloud, FileText, CheckCircle2, AlertCircle, Loader2, Download } from 'lucide-react'
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts'

function App() {
  const [activeTab, setActiveTab] = useState('single')
  const [history, setHistory] = useState([])
  
  // Single Prediction State
  const [sentenceA, setSentenceA] = useState('')
  const [sentenceB, setSentenceB] = useState('')
  const [singleLoading, setSingleLoading] = useState(false)
  const [singleResult, setSingleResult] = useState(null)
  const [singleError, setSingleError] = useState(null)

  // Batch Prediction State
  const [batchFile, setBatchFile] = useState(null)
  const [batchLoading, setBatchLoading] = useState(false)
  const [batchResults, setBatchResults] = useState([])
  const [batchError, setBatchError] = useState(null)
  const fileInputRef = useRef(null)

  // Load history on mount
  useEffect(() => {
    const saved = localStorage.getItem('nsp_history')
    if (saved) {
      setHistory(JSON.parse(saved))
    }
  }, [])

  // Save history helper
  const saveToHistory = (item) => {
    const newHistory = [item, ...history].slice(0, 50) // Keep last 50
    setHistory(newHistory)
    localStorage.setItem('nsp_history', JSON.stringify(newHistory))
  }

  const clearHistory = () => {
    setHistory([])
    localStorage.removeItem('nsp_history')
  }

  const loadFromHistory = (item) => {
    setSentenceA(item.sentenceA)
    setSentenceB(item.sentenceB)
    setSingleResult(item.result)
    setSingleError(null)
    setActiveTab('single')
  }

  const handleSinglePredict = async (e) => {
    e.preventDefault()
    if (!sentenceA.trim() || !sentenceB.trim()) return

    setSingleLoading(true)
    setSingleError(null)
    setSingleResult(null)

    try {
      const response = await fetch('http://127.0.0.1:8000/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sentence_a: sentenceA, sentence_b: sentenceB }),
      })

      if (!response.ok) throw new Error('Lỗi kết nối tới Server API')

      const data = await response.json()
      const resData = {
        isNext: data.is_next_prob * 100,
        notNext: data.not_next_prob * 100
      }
      setSingleResult(resData)
      
      saveToHistory({
        id: Date.now(),
        sentenceA,
        sentenceB,
        result: resData
      })
    } catch (err) {
      setSingleError(err.message)
    } finally {
      setSingleLoading(false)
    }
  }

  const handleFileChange = (e) => {
    const file = e.target.files[0]
    if (file) {
      if (file.name.endsWith('.txt') || file.name.endsWith('.csv')) {
        setBatchFile(file)
        setBatchError(null)
      } else {
        setBatchError("Chỉ chấp nhận file định dạng .txt hoặc .csv")
        setBatchFile(null)
      }
    }
  }

  const handleBatchPredict = async () => {
    if (!batchFile) return

    setBatchLoading(true)
    setBatchError(null)
    setBatchResults([])

    const formData = new FormData()
    formData.append('file', batchFile)

    try {
      const response = await fetch('http://127.0.0.1:8000/api/predict/batch', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errData = await response.json()
        throw new Error(errData.detail || 'Lỗi xử lý file')
      }

      const data = await response.json()
      setBatchResults(data.results)
    } catch (err) {
      setBatchError(err.message)
    } finally {
      setBatchLoading(false)
    }
  }

  const exportToCSV = () => {
    if (batchResults.length === 0) return
    let csvContent = "data:text/csv;charset=utf-8,ID,Cau 1,Cau 2,IsNext_Prob,NotNext_Prob,Ket_luan\n"
    batchResults.forEach(row => {
      const isNext = (row.is_next_prob * 100).toFixed(2)
      const notNext = (row.not_next_prob * 100).toFixed(2)
      const ketLuan = row.is_next_prob > 0.5 ? "Logic" : "Khong lien quan"
      const csvRow = `${row.id},"${row.sentence_a.replace(/"/g, '""')}","${row.sentence_b.replace(/"/g, '""')}",${isNext},${notNext},${ketLuan}`
      csvContent += csvRow + "\n"
    })
    const encodedUri = encodeURI(csvContent)
    const link = document.createElement("a")
    link.setAttribute("href", encodedUri)
    link.setAttribute("download", "bert_nsp_results.csv")
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  const validCount = batchResults.filter(r => r.is_next_prob > 0.5).length
  const invalidCount = batchResults.length - validCount
  const chartData = [
    { name: 'Hợp logic', value: validCount, color: '#10b981' },
    { name: 'Không liên quan', value: invalidCount, color: '#ef4444' }
  ]

  return (
    <div className="dashboard-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <Activity size={28} className="logo-icon" />
          <h2 className="sidebar-title">BERT Engine</h2>
        </div>

        <div className="history-section">
          <div className="history-header">
            <span><History size={16} style={{display:'inline', verticalAlign:'text-bottom', marginRight:'6px'}}/> Lịch sử</span>
            {history.length > 0 && (
              <button className="btn-clear" onClick={clearHistory} title="Xóa lịch sử">
                <Trash2 size={16} />
              </button>
            )}
          </div>
          
          <div className="history-list">
            {history.length === 0 ? (
              <div style={{color: 'var(--text-muted)', fontSize: '0.9rem', textAlign: 'center', marginTop: '2rem'}}>
                Chưa có dữ liệu
              </div>
            ) : (
              history.map(item => (
                <div key={item.id} className="history-item" onClick={() => loadFromHistory(item)}>
                  <div className="history-text"><strong>A:</strong> {item.sentenceA}</div>
                  <div className="history-text"><strong>B:</strong> {item.sentenceB}</div>
                  <div style={{marginTop: '0.5rem'}}>
                    {item.result.isNext > 50 ? (
                      <span className="history-badge badge-success">Logic ({item.result.isNext.toFixed(0)}%)</span>
                    ) : (
                      <span className="history-badge badge-error">Không l.quan ({item.result.notNext.toFixed(0)}%)</span>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <div className="top-bar">
          <div className="tabs">
            <button 
              className={`tab ${activeTab === 'single' ? 'active' : ''}`}
              onClick={() => setActiveTab('single')}
            >
              <LayoutDashboard size={18} /> Phân tích Đơn
            </button>
            <button 
              className={`tab ${activeTab === 'batch' ? 'active' : ''}`}
              onClick={() => setActiveTab('batch')}
            >
              <FileText size={18} /> Phân tích Hàng loạt
            </button>
          </div>
        </div>

        <div className="glass-panel">
          {activeTab === 'single' && (
            <div className="tab-content fade-in">
              <h2 style={{marginBottom: '2rem', fontSize: '1.8rem'}}>Phân tích Ngữ cảnh</h2>
              
              <form onSubmit={handleSinglePredict}>
                <div className="input-group">
                  <label className="input-label">Câu 1 (Câu mở đầu)</label>
                  <textarea
                    className="input-field"
                    value={sentenceA}
                    onChange={(e) => setSentenceA(e.target.value)}
                    placeholder="Nhập câu thứ nhất..."
                  />
                </div>

                <div className="input-group">
                  <label className="input-label">Câu 2 (Câu tiếp nối)</label>
                  <textarea
                    className="input-field"
                    value={sentenceB}
                    onChange={(e) => setSentenceB(e.target.value)}
                    placeholder="Nhập câu thứ hai..."
                  />
                </div>

                <button type="submit" className="btn-submit" disabled={singleLoading || !sentenceA.trim() || !sentenceB.trim()}>
                  {singleLoading ? <><Loader2 size={20} className="spinner"/> Đang xử lý AI...</> : 'Kiểm tra 🚀'}
                </button>
              </form>

              {singleError && (
                <div style={{color: 'var(--error-color)', marginTop: '1rem', textAlign: 'center'}}>
                  <AlertCircle size={20} style={{display:'inline', verticalAlign:'middle', marginRight:'5px'}}/> 
                  {singleError}
                </div>
              )}

              {singleResult && (
                <div className="results-grid">
                  <div className="result-card">
                    <div className="result-header">
                      <strong><CheckCircle2 size={18} style={{verticalAlign:'middle', marginRight:'5px', color:'var(--success-color)'}}/> Hợp logic (IsNext)</strong>
                      <span className="text-success" style={{fontWeight:'bold'}}>{singleResult.isNext.toFixed(2)}%</span>
                    </div>
                    <div className="progress-bg">
                      <div className="progress-fill fill-success" style={{ width: `${singleResult.isNext}%` }}></div>
                    </div>
                  </div>

                  <div className="result-card">
                    <div className="result-header">
                      <strong><AlertCircle size={18} style={{verticalAlign:'middle', marginRight:'5px', color:'var(--error-color)'}}/> Không liên quan</strong>
                      <span className="text-error" style={{fontWeight:'bold'}}>{singleResult.notNext.toFixed(2)}%</span>
                    </div>
                    <div className="progress-bg">
                      <div className="progress-fill fill-error" style={{ width: `${singleResult.notNext}%` }}></div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === 'batch' && (
            <div className="tab-content fade-in">
              <h2 style={{marginBottom: '2rem', fontSize: '1.8rem'}}>Phân tích Hàng loạt (Batch)</h2>
              <p style={{color: 'var(--text-muted)', marginBottom: '2rem'}}>
                Tải lên file <code>.csv</code> hoặc <code>.txt</code>. Mỗi dòng chứa 2 câu, ngăn cách nhau bằng dấu phẩy.
              </p>

              <div 
                className="upload-zone"
                onClick={() => fileInputRef.current?.click()}
              >
                <UploadCloud size={48} className="upload-icon" />
                <div className="upload-text">
                  {batchFile ? batchFile.name : 'Click để chọn File Upload'}
                </div>
                <div className="upload-hint">Chỉ hỗ trợ .txt, .csv (Tối đa 10MB)</div>
                <input 
                  type="file" 
                  ref={fileInputRef} 
                  style={{display: 'none'}} 
                  accept=".txt,.csv"
                  onChange={handleFileChange}
                />
              </div>

              {batchError && (
                <div style={{color: 'var(--error-color)', marginBottom: '1rem', textAlign: 'center'}}>
                  <AlertCircle size={18} style={{display:'inline', verticalAlign:'middle'}}/> {batchError}
                </div>
              )}

              <button 
                className="btn-submit" 
                onClick={handleBatchPredict}
                disabled={!batchFile || batchLoading}
              >
                {batchLoading ? <><Loader2 size={20} className="spinner"/> Đang chạy AI Hàng loạt...</> : 'Bắt đầu Xử lý ⚡'}
              </button>

              {batchResults.length > 0 && (
                <div style={{marginTop: '3rem'}}>
                  <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2rem'}}>
                    <h3 style={{fontSize: '1.4rem'}}>Tổng quan Kết quả</h3>
                    <button 
                      onClick={exportToCSV}
                      style={{
                        background: 'rgba(255, 255, 255, 0.1)', border: '1px solid var(--glass-border)',
                        color: 'white', padding: '0.75rem 1.5rem', borderRadius: '8px', cursor: 'pointer',
                        display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: '600'
                      }}
                    >
                      <Download size={18} /> Tải về CSV
                    </button>
                  </div>

                  <div style={{display: 'flex', gap: '2rem', flexWrap: 'wrap'}}>
                    <div className="result-card" style={{flex: '1', minWidth: '300px', display: 'flex', justifyContent: 'center', alignItems: 'center'}}>
                      <div style={{width: '100%', height: '250px'}}>
                        <ResponsiveContainer width="100%" height="100%">
                          <PieChart>
                            <Pie data={chartData} cx="50%" cy="50%" innerRadius={60} outerRadius={80} paddingAngle={5} dataKey="value">
                              {chartData.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} />
                              ))}
                            </Pie>
                            <Tooltip contentStyle={{backgroundColor: 'rgba(15, 23, 42, 0.9)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px'}} />
                            <Legend verticalAlign="bottom" height={36}/>
                          </PieChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                    
                    <div className="result-card" style={{flex: '2', minWidth: '300px'}}>
                      <h4 style={{marginBottom: '1rem', color: 'var(--text-muted)'}}>Chi tiết Dữ liệu</h4>
                      <div className="table-container" style={{marginTop: 0, maxHeight: '200px', overflowY: 'auto'}}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>ID</th>
                              <th>Câu 1</th>
                              <th>Câu 2</th>
                              <th>IsNext (%)</th>
                              <th>Kết luận</th>
                            </tr>
                          </thead>
                          <tbody>
                            {batchResults.map(row => (
                              <tr key={row.id}>
                                <td>{row.id}</td>
                                <td style={{fontSize: '0.9rem'}}>{row.sentence_a}</td>
                                <td style={{fontSize: '0.9rem'}}>{row.sentence_b}</td>
                                <td style={{fontWeight: 'bold'}}>
                                  {(row.is_next_prob * 100).toFixed(1)}%
                                </td>
                                <td>
                                  {row.is_next_prob > 0.5 ? (
                                    <span className="history-badge badge-success">Logic</span>
                                  ) : (
                                    <span className="history-badge badge-error">Sai</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  )
}

export default App
