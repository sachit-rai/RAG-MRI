/**
 * API client for brain MRI analysis backend
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

export interface PredictionResponse {
  session_id: string;
  predicted_class: string;
  confidence: number;
  all_probabilities: Record<string, number>;
  top_3_predictions: [string, number][];
  message: string;
}

export interface ChatRequest {
  session_id: string;
  message: string;
}

export interface ChatResponse {
  session_id: string;
  message: string;
  sources: Array<{
    content: string;
    metadata?: Record<string, any>;
  }>;
  timestamp: string;
}

export interface ContextDocument {
  content: string;
  metadata?: Record<string, any>;
}

export interface ConversationHistoryResponse {
  session_id: string;
  retrieved_documents: ContextDocument[];
  message: string;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = 'ApiError';
  }
}

/**
 * Upload MRI image and get prediction
 */
export async function predictTumor(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Failed to analyze MRI' }));
    throw new ApiError(response.status, error.detail || 'Failed to analyze MRI');
  }

  return response.json();
}

/**
 * Send chat message and get AI response
 */
export async function sendChatMessage(request: ChatRequest): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Failed to send message' }));
    throw new ApiError(response.status, error.detail || 'Failed to send message');
  }

  return response.json();
}

/**
 * Get conversation context documents
 */
export async function getContext(sessionId: string): Promise<ConversationHistoryResponse> {
  const response = await fetch(`${API_BASE_URL}/context/${sessionId}`, {
    method: 'GET',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Failed to fetch context' }));
    throw new ApiError(response.status, error.detail || 'Failed to fetch context');
  }

  return response.json();
}
