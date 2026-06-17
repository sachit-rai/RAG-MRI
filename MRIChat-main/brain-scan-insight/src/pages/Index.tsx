import { useState } from 'react';
import { Brain } from 'lucide-react';
import { FileUpload } from '@/components/FileUpload';
import { LoadingAnimation } from '@/components/LoadingAnimation';
import { ResultCard } from '@/components/ResultCard';
import { ChatBox } from '@/components/ChatBox';
import { predictTumor, type PredictionResponse } from '@/lib/api';
import { useToast } from '@/hooks/use-toast';

const Index = () => {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const { toast } = useToast();

  const handleFileSelect = async (file: File) => {
    try {
      setLoading(true);
      setResult(null);
      
      const prediction = await predictTumor(file);
      setResult(prediction);
      
      toast({
        title: 'Analysis Complete',
        description: 'Your MRI scan has been analyzed successfully.',
      });
    } catch (error: any) {
      toast({
        title: 'Analysis Failed',
        description: error.message || 'Failed to analyze MRI scan',
        variant: 'destructive',
      });
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setResult(null);
  };

  return (
    <div className="min-h-screen bg-gradient-secondary">
      {/* Header */}
      <header className="border-b bg-card shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-primary flex items-center justify-center">
              <Brain className="w-6 h-6 text-primary-foreground" />
            </div>
            <div>
              <h1 className="text-xl font-bold">Brain MRI Analysis</h1>
              <p className="text-sm text-muted-foreground">
                AI-Powered Tumor Detection System
              </p>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        <div className="max-w-4xl mx-auto space-y-8">
          {/* Upload Section */}
          {!result && !loading && (
            <div className="space-y-4">
              <div className="text-center space-y-2">
                <h2 className="text-3xl font-bold">Upload Brain MRI Scan</h2>
                <p className="text-muted-foreground max-w-2xl mx-auto">
                  Upload a brain MRI image to receive an AI-powered tumor classification analysis.
                  Our system will identify potential tumor types and provide detailed insights.
                </p>
              </div>
              <FileUpload onFileSelect={handleFileSelect} isLoading={loading} />
            </div>
          )}

          {/* Loading State */}
          {loading && <LoadingAnimation />}

          {/* Results Section */}
          {result && !loading && (
            <div className="space-y-8">
              <div className="flex items-center justify-between">
                <h2 className="text-2xl font-bold">Analysis Results</h2>
                <button
                  onClick={handleReset}
                  className="text-sm text-primary hover:underline"
                >
                  Analyze Another Scan
                </button>
              </div>

              <ResultCard result={result} />

              <ChatBox sessionId={result.session_id} />
            </div>
          )}
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t mt-16 py-6">
        <div className="container mx-auto px-4 text-center text-sm text-muted-foreground">
          <p>Brain MRI Analysis System - For Educational Purposes</p>
        </div>
      </footer>
    </div>
  );
};

export default Index;
