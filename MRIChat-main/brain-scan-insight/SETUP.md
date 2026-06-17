# Brain MRI Analysis Frontend - Setup Guide

## Quick Start

1. **Install dependencies:**
   ```bash
   npm install
   ```

2. **Configure API endpoint:**
   - Copy `.env.example` to `.env`
   - Update `VITE_API_BASE_URL` to point to your backend
   
   ```bash
   cp .env.example .env
   ```
   
   Example `.env`:
   ```
   VITE_API_BASE_URL=http://localhost:8000/api/v1
   ```

3. **Run development server:**
   ```bash
   npm run dev
   ```

4. **Access the app:**
   Open http://localhost:8080 in your browser

## Features

- **Drag & Drop Upload**: Easy MRI image upload interface
- **Real-time Analysis**: Instant tumor classification with confidence scores
- **Explanation View**: View supporting medical literature and context
- **AI Chat**: Ask questions about the diagnosis using RAG-powered responses
- **Responsive Design**: Works on desktop and mobile devices

## API Integration

The frontend expects these backend endpoints:

- `POST /api/v1/predict` - Upload MRI image, get prediction
- `POST /api/v1/chat` - Send chat message, get AI response
- `GET /api/v1/context/{session_id}` - Get supporting documents

Make sure your FastAPI backend is running before using the frontend.

## Project Structure

```
src/
├── components/         # Reusable UI components
│   ├── FileUpload.tsx     # Drag & drop upload
│   ├── LoadingAnimation.tsx
│   ├── ResultCard.tsx     # Display prediction results
│   ├── ChatBox.tsx        # Chat interface
│   └── ExplanationPanel.tsx
├── lib/
│   └── api.ts         # API client functions
├── pages/
│   └── Index.tsx      # Main page
└── index.css          # Design system & styles
```

## Tech Stack

- React 18
- TypeScript
- Tailwind CSS
- Vite
- shadcn/ui components

## For Submission

This project demonstrates:
- Clean, maintainable React code
- TypeScript for type safety
- Proper error handling
- Responsive design
- API integration
- User-friendly interface
