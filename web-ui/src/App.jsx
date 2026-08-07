import { useState } from 'react'

function App() {
  const [sentenceA, setSentenceA] = useState('')
  const [sentenceB, setSentenceB] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handlePredict = async (e) => {
    e.preventDefault()
    
    if (!sentenceA.trim() || !sentenceB.trim()) {
      setError("Vui lòng nhập đầy đủ cả hai câu.")
      return
    }

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await fetch('http://127.0.0.1:8000/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          sentence_a: sentenceA,
          sentence_b: sentenceB
        }),
      })

      if (!response.ok) {
        const errorData = await response.json()
        throw new Error(errorData.detail || 'Lỗi kết nối tới Server')
      }

      const data = await response.json()
      setResult({
        isNext: data.is_next_prob * 100,
        notNext: data.not_next_prob * 100
      })
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-container">
      <header className="header">
        <h1 className="title">BERT NSP Engine</h1>
        <p className="subtitle">
          AI Tiếng Việt phân tích tính logic và ngữ cảnh của văn bản.
        </p>
      </header>

      <form onSubmit={handlePredict}>
        <div className="input-group">
          <label className="input-label" htmlFor="sentenceA">Câu 1 (Câu mở đầu)</label>
          <textarea
            id="sentenceA"
            className="input-field"
            value={sentenceA}
            onChange={(e) => setSentenceA(e.target.value)}
            placeholder="Ví dụ: Cơn bão số 3 đổ bộ vào đất liền mang theo mưa lớn..."
          />
        </div>

        <div className="input-group">
          <label className="input-label" htmlFor="sentenceB">Câu 2 (Câu tiếp nối)</label>
          <textarea
            id="sentenceB"
            className="input-field"
            value={sentenceB}
            onChange={(e) => setSentenceB(e.target.value)}
            placeholder="Ví dụ: Nhiều cây xanh trên đường phố đã bị gãy đổ..."
          />
        </div>

        <button 
          type="submit" 
          className="btn-submit" 
          disabled={loading || !sentenceA.trim() || !sentenceB.trim()}
        >
          {loading ? (
            <><span className="spinner"></span> Đang phân tích...</>
          ) : (
            'Kiểm tra Ngữ cảnh 🚀'
          )}
        </button>
      </form>

      {error && (
        <div className="error-message">
          ⚠️ {error}
        </div>
      )}

      {result && (
        <div className="results-container">
          <div className="result-card">
            <div className="result-header">
              <span className="result-label">Hợp logic (IsNext)</span>
              <span className="result-value text-success">{result.isNext.toFixed(2)}%</span>
            </div>
            <div className="progress-bg">
              <div 
                className="progress-fill fill-success" 
                style={{ width: `${result.isNext}%` }}
              ></div>
            </div>
          </div>

          <div className="result-card">
            <div className="result-header">
              <span className="result-label">Không liên quan (NotNext)</span>
              <span className="result-value text-error">{result.notNext.toFixed(2)}%</span>
            </div>
            <div className="progress-bg">
              <div 
                className="progress-fill fill-error" 
                style={{ width: `${result.notNext}%` }}
              ></div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
