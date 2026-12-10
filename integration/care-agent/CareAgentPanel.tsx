'use client';

import { useState } from 'react';
import { useAuth } from '@/context/AuthContext';
import { apiClient, errorMessage, isRecord } from '@/services/config';

export function CareAgentPanel() {
  const { user } = useAuth();
  // Remount on account change: never retain a previous account's conversation in the UI.
  return user ? <Conversation key={user.id} /> : <p>Đăng nhập để sử dụng trợ lý điều phối.</p>;
}

function Conversation() {
  const [message, setMessage] = useState('');
  const [conversation, setConversation] = useState<string>();
  const [responses, setResponses] = useState<Record<string, unknown>[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true); setError('');
    try {
      const result: unknown = (await apiClient.post('/assistant/agent/chat', {
        message, ...(conversation ? { conversation_id: conversation } : {}),
      })).data;
      if (!isRecord(result) || typeof result.message !== 'string' || typeof result.conversation_id !== 'string')
        throw new Error('Phản hồi trợ lý không hợp lệ');
      setConversation(result.conversation_id);
      setResponses(previous => [...previous.slice(-19), result]);
      setMessage('');
    } catch (err) { setError(errorMessage(err)); }
    finally { setBusy(false); }
  }
  async function clear() {
    setBusy(true); setError('');
    try {
      if (conversation) await apiClient.delete('/assistant/agent/conversations/' + conversation);
      setConversation(undefined); setResponses([]);
    } catch (err) { setError(errorMessage(err)); }
    finally { setBusy(false); }
  }
  return <section className="space-y-3 rounded-xl border p-4" aria-label="Trợ lý điều phối">
    <h2 className="font-semibold">Trợ lý điều phối khám bệnh</h2>
    <p className="text-sm">Mô tả nhu cầu khám hoặc triệu chứng. Chọn bác sĩ, giờ khám và các thao tác cụ thể ở bảng chức năng bên dưới.</p>
    <div aria-live="polite" className="space-y-3">
      {responses.map((response, i) => <article key={i} className="rounded-lg bg-slate-50 p-3">
        <p>{String(response.message)}</p>
        {isRecord(response.structured_data) && <details><summary>Xem kết quả từ MedicalCare</summary>
          <pre className="overflow-auto whitespace-pre-wrap text-sm">{JSON.stringify(response.structured_data, null, 2)}</pre>
        </details>}
      </article>)}
    </div>
    <form onSubmit={submit} className="flex gap-2">
      <input aria-label="Nhu cầu khám hoặc triệu chứng" className="min-w-0 flex-1 rounded border p-2"
        value={message} onChange={event => setMessage(event.target.value)} maxLength={4000} required disabled={busy} />
      <button type="submit" disabled={busy} className="rounded bg-blue-700 px-4 text-white">Gửi</button>
      <button type="button" onClick={clear} disabled={busy}>Xóa hội thoại</button>
    </form>
    {error && <p role="alert">{error}</p>}
  </section>;
}
