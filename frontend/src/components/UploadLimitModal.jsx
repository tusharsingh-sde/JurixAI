import { useEffect } from 'react'
import { AlertTriangle, FileWarning, X } from 'lucide-react'
import { MAX_SINGLE_FILE_MB, MAX_TOTAL_BATCH_MB } from '../utils/documentUpload'

export default function UploadLimitModal({ modal, onClose }) {
  useEffect(() => {
    if (!modal) return undefined
    const onKeyDown = (event) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [modal, onClose])

  if (!modal) return null

  return (
    <div
      className="upload-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="upload-limit-modal-title"
      onClick={onClose}
    >
      <div
        className="upload-modal-card"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="upload-modal-head">
          <div className="upload-modal-icon">
            <AlertTriangle size={20} />
          </div>
          <div className="upload-modal-title-wrap">
            <span className="upload-modal-kicker">UPLOAD GUARD</span>
            <h3 id="upload-limit-modal-title">
              {modal.title || 'Some files could not be attached'}
            </h3>
          </div>
          <button
            type="button"
            className="icon-btn upload-modal-close"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={16} />
          </button>
        </div>

        <p className="upload-modal-rules">
          JurixAI supports <strong>PDF, JPG, JPEG, PNG, and WEBP</strong> up to{' '}
          <strong>{MAX_SINGLE_FILE_MB} MB per file</strong> and{' '}
          <strong>{MAX_TOTAL_BATCH_MB} MB total</strong> per batch.
        </p>

        <ul className="upload-modal-list">
          {(modal.items || []).map((item, idx) => (
            <li key={`${item.name}-${idx}`} className="upload-modal-item">
              <FileWarning size={15} className="upload-modal-item-icon" />
              <div className="upload-modal-item-body">
                <div className="upload-modal-item-top">
                  <strong title={item.name}>{item.name}</strong>
                  <span>{item.sizeLabel}</span>
                </div>
                <p>{item.reason}</p>
              </div>
            </li>
          ))}
        </ul>

        <div className="upload-modal-actions">
          <button type="button" className="upload-modal-btn" onClick={onClose}>
            Got it
          </button>
        </div>
      </div>
    </div>
  )
}
