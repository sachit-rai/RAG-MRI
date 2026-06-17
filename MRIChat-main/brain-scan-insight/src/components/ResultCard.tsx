import { Brain, TrendingUp } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import type { PredictionResponse } from '@/lib/api';

interface ResultCardProps {
  result: PredictionResponse;
}

export function ResultCard({ result }: ResultCardProps) {
  const formatClassName = (className: string) => {
    return className
      .split('_')
      .map(word => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-success';
    if (confidence >= 0.6) return 'text-primary';
    return 'text-muted-foreground';
  };

  return (
    <Card className="p-8">
      <div className="space-y-6">
        {/* Header */}
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl bg-gradient-primary flex items-center justify-center">
              <Brain className="w-6 h-6 text-primary-foreground" />
            </div>
            <div>
              <h3 className="text-2xl font-bold">
                {formatClassName(result.predicted_class)}
              </h3>
              <p className="text-sm text-muted-foreground">
                Analysis Complete
              </p>
            </div>
          </div>
          
          <Badge
            variant="secondary"
            className={`text-lg font-semibold ${getConfidenceColor(result.confidence)}`}
          >
            {(result.confidence * 100).toFixed(1)}%
          </Badge>
        </div>

        {/* Confidence Bar */}
        <div className="space-y-2">
          <div className="flex justify-between text-sm">
            <span className="text-muted-foreground">Confidence Level</span>
            <span className="font-medium">{(result.confidence * 100).toFixed(1)}%</span>
          </div>
          <Progress value={result.confidence * 100} className="h-2" />
        </div>

        {/* Top Predictions */}
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium">
            <TrendingUp className="w-4 h-4 text-primary" />
            <span>Top Predictions</span>
          </div>
          
          <div className="space-y-2">
            {result.top_3_predictions.map(([className, prob], index) => (
              <div key={className} className="flex items-center gap-3">
                <span className="text-xs text-muted-foreground w-4">
                  #{index + 1}
                </span>
                <div className="flex-1">
                  <div className="flex justify-between text-sm mb-1">
                    <span className="font-medium">
                      {formatClassName(className)}
                    </span>
                    <span className="text-muted-foreground">
                      {(prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <Progress value={prob * 100} className="h-1.5" />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Card>
  );
}
