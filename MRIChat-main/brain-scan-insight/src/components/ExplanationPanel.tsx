import { useState, useEffect } from 'react';
import { X, FileText, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { ScrollArea } from '@/components/ui/scroll-area';
import { getContext, type ConversationHistoryResponse } from '@/lib/api';
import { useToast } from '@/hooks/use-toast';

interface ExplanationPanelProps {
  sessionId: string;
  onClose: () => void;
}

export function ExplanationPanel({ sessionId, onClose }: ExplanationPanelProps) {
  const [context, setContext] = useState<ConversationHistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const { toast } = useToast();

  useEffect(() => {
    const fetchContext = async () => {
      try {
        setLoading(true);
        const data = await getContext(sessionId);
        setContext(data);
      } catch (error) {
        toast({
          title: 'Error',
          description: 'Failed to load explanation context',
          variant: 'destructive',
        });
      } finally {
        setLoading(false);
      }
    };

    fetchContext();
  }, [sessionId, toast]);

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <Card className="w-full max-w-2xl max-h-[80vh] flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-primary flex items-center justify-center">
              <FileText className="w-5 h-5 text-primary-foreground" />
            </div>
            <div>
              <h3 className="text-lg font-semibold">Medical Context</h3>
              <p className="text-sm text-muted-foreground">
                Supporting information from medical literature
              </p>
            </div>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose}>
            <X className="w-4 h-4" />
          </Button>
        </div>

        {/* Content */}
        <ScrollArea className="flex-1 p-6">
          {loading ? (
            <div className="flex items-center justify-center py-12">
              <Loader2 className="w-8 h-8 animate-spin text-primary" />
            </div>
          ) : context && context.retrieved_documents.length > 0 ? (
            <div className="space-y-4">
              {context.retrieved_documents.map((doc, index) => (
                <div
                  key={index}
                  className="p-4 rounded-lg bg-muted/50 border border-border"
                >
                  <div className="flex items-center gap-2 mb-2">
                    <span className="text-xs font-medium text-primary">
                      Source {index + 1}
                    </span>
                  </div>
                  <p className="text-sm leading-relaxed whitespace-pre-wrap">
                    {doc.content}
                  </p>
                  {doc.metadata && Object.keys(doc.metadata).length > 0 && (
                    <div className="mt-3 pt-3 border-t border-border/50">
                      <p className="text-xs text-muted-foreground">
                        {JSON.stringify(doc.metadata, null, 2)}
                      </p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <div className="text-center py-12 text-muted-foreground">
              <FileText className="w-12 h-12 mx-auto mb-3 opacity-50" />
              <p>No context documents available</p>
            </div>
          )}
        </ScrollArea>
      </Card>
    </div>
  );
}
