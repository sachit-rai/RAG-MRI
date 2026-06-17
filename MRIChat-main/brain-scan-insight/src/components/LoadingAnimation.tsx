import { Brain, Loader2 } from 'lucide-react';
import { Card } from '@/components/ui/card';

export function LoadingAnimation() {
  return (
    <Card className="p-12">
      <div className="flex flex-col items-center gap-6">
        <div className="relative">
          <div className="w-24 h-24 rounded-full bg-gradient-primary flex items-center justify-center animate-pulse">
            <Brain className="w-12 h-12 text-primary-foreground" />
          </div>
          <Loader2 className="w-32 h-32 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 text-primary animate-spin" />
        </div>
        
        <div className="text-center space-y-2">
          <h3 className="text-xl font-semibold">Analyzing MRI Scan</h3>
          <p className="text-muted-foreground">
            Our AI is processing your brain MRI image...
          </p>
        </div>

        <div className="flex gap-2">
          <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
          <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
          <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
        </div>
      </div>
    </Card>
  );
}
