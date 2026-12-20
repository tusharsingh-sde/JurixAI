export const MAX_DOC_CONTEXT_CHARS = 30000
export const MAX_SINGLE_FILE_MB = 30
export const MAX_TOTAL_BATCH_MB = 60
export const MAX_SINGLE_FILE_BYTES = MAX_SINGLE_FILE_MB * 1024 * 1024
export const MAX_TOTAL_BATCH_BYTES = MAX_TOTAL_BATCH_MB * 1024 * 1024
export const MAX_DOC_NAME_CHARS = 255

export const ALLOWED_FILE_EXTENSIONS = ['.pdf', '.jpg', '.jpeg', '.png', '.webp']
export const FILE_INPUT_ACCEPT =
  '.pdf,.jpg,.jpeg,.png,.webp,application/pdf,image/jpeg,image/png,image/webp'

export const DEFAULT_MULTI_DOC_PROMPT =
  'Please review the attached document(s) and explain the key details, risks, deadlines, and recommended next steps.'

const COMBINED_TRUNCATION_SUFFIX = '\n[...truncated to fit 30,000-char combined limit]'

export function getFileExtension(filename = '') {
  const idx = filename.lastIndexOf('.')
  return idx >= 0 ? filename.slice(idx).toLowerCase() : ''
}

export function formatFileSize(bytes = 0) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB'
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(bytes >= 10 * 1024 * 1024 ? 1 : 2)} MB`
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`
}

export function capDocumentName(name = '', maxChars = MAX_DOC_NAME_CHARS) {
  const cleaned = String(name || '').trim()
  if (!cleaned) return 'Uploaded Document'
  if (cleaned.length <= maxChars) return cleaned
  return `${cleaned.slice(0, maxChars - 3).replace(/[,\s]+$/, '')}...`
}

/**
 * Validate newly selected/dropped files against allowed formats,
 * 30 MB single-file limit, and 60 MB cumulative batch limit.
 */
export function validateSelectedFiles(incomingFiles, existingStagedFiles = []) {
  const list = Array.from(incomingFiles || [])
  const accepted = []
  const rejected = []

  let runningBatchBytes = existingStagedFiles.reduce(
    (sum, item) => sum + (Number(item?.size) || 0),
    0
  )

  for (const file of list) {
    const ext = getFileExtension(file?.name)
    const size = Number(file?.size) || 0

    if (!ALLOWED_FILE_EXTENSIONS.includes(ext)) {
      rejected.push({
        name: file?.name || 'Unnamed file',
        size,
        sizeLabel: formatFileSize(size),
        reason: 'Unsupported file type. Allowed formats: PDF, JPG, JPEG, PNG, WEBP.',
      })
      continue
    }

    if (size === 0) {
      rejected.push({
        name: file.name,
        size,
        sizeLabel: '0 KB',
        reason: 'File is empty (0 bytes).',
      })
      continue
    }

    if (size > MAX_SINGLE_FILE_BYTES) {
      rejected.push({
        name: file.name,
        size,
        sizeLabel: formatFileSize(size),
        reason: `Exceeds the ${MAX_SINGLE_FILE_MB} MB single-file limit.`,
      })
      continue
    }

    if (runningBatchBytes + size > MAX_TOTAL_BATCH_BYTES) {
      rejected.push({
        name: file.name,
        size,
        sizeLabel: formatFileSize(size),
        reason: `Adding this file (${formatFileSize(size)}) would exceed the ${MAX_TOTAL_BATCH_MB} MB total batch limit (current total: ${formatFileSize(runningBatchBytes)}).`,
      })
      continue
    }

    runningBatchBytes += size
    accepted.push(file)
  }

  return { accepted, rejected }
}

/**
 * Combine 1 or more ready documents into <= 30,000 chars and <= 255-char filename.
 * Multi-doc inputs use fair-share allocation so shorter docs stay intact
 * while longer docs split the remaining budget evenly.
 */
export function combineDocumentPayload(readyDocs = []) {
  if (!Array.isArray(readyDocs) || readyDocs.length === 0) {
    return {
      document_name: null,
      document_text: null,
      isCombinedTruncated: false,
      totalChars: 0,
    }
  }

  if (readyDocs.length === 1) {
    const doc = readyDocs[0]
    const rawText = (doc.extractedText || '').trim()
    const isClientTrimmed = rawText.length > MAX_DOC_CONTEXT_CHARS
    const finalText = isClientTrimmed
      ? rawText.slice(0, MAX_DOC_CONTEXT_CHARS)
      : rawText
    return {
      document_name: capDocumentName(doc.name),
      document_text: finalText,
      isCombinedTruncated: isClientTrimmed,
      totalChars: finalText.length,
    }
  }

  const joinedNames = readyDocs.map((d) => d.name).join(', ')
  const document_name = capDocumentName(joinedNames)

  const entries = readyDocs.map((doc) => ({
    header: `=== Document: ${doc.name} ===\n`,
    text: (doc.extractedText || '').trim(),
  }))

  const separatorLen = 2 * (entries.length - 1)
  const untruncatedLen =
    entries.reduce((sum, item) => sum + item.header.length + item.text.length, 0) +
    separatorLen

  if (untruncatedLen <= MAX_DOC_CONTEXT_CHARS) {
    const combined = entries.map((item) => `${item.header}${item.text}`).join('\n\n')
    return {
      document_name,
      document_text: combined,
      isCombinedTruncated: false,
      totalChars: combined.length,
    }
  }

  const headersLen = entries.reduce((sum, item) => sum + item.header.length, 0)
  let remainingBudget = Math.max(0, MAX_DOC_CONTEXT_CHARS - headersLen - separatorLen)
  const allocations = new Array(entries.length).fill(0)
  let unallocated = entries.map((_, idx) => idx)

  // Water-filling fair share: preserve short documents in full first
  while (unallocated.length > 0) {
    const fairShare = Math.floor(remainingBudget / unallocated.length)
    const fitting = unallocated.filter((idx) => entries[idx].text.length <= fairShare)
    if (fitting.length === 0) {
      break
    }
    for (const idx of fitting) {
      allocations[idx] = entries[idx].text.length
      remainingBudget -= entries[idx].text.length
    }
    unallocated = unallocated.filter((idx) => entries[idx].text.length > fairShare)
  }

  if (unallocated.length > 0) {
    const baseShare = Math.floor(remainingBudget / unallocated.length)
    let extra = remainingBudget % unallocated.length
    for (const idx of unallocated) {
      allocations[idx] = baseShare + (extra > 0 ? 1 : 0)
      if (extra > 0) extra -= 1
    }
  }

  const sections = entries.map((item, idx) => {
    const budget = allocations[idx]
    if (item.text.length <= budget) {
      return `${item.header}${item.text}`
    }
    if (budget <= COMBINED_TRUNCATION_SUFFIX.length) {
      return `${item.header}${item.text.slice(0, budget)}`.slice(
        0,
        item.header.length + budget
      )
    }
    const keptBody = item.text
      .slice(0, budget - COMBINED_TRUNCATION_SUFFIX.length)
      .trimEnd()
    return `${item.header}${keptBody}${COMBINED_TRUNCATION_SUFFIX}`
  })

  let combined = sections.join('\n\n')
  if (combined.length > MAX_DOC_CONTEXT_CHARS) {
    combined = combined.slice(0, MAX_DOC_CONTEXT_CHARS)
  }

  return {
    document_name,
    document_text: combined,
    isCombinedTruncated: true,
    totalChars: combined.length,
  }
}
