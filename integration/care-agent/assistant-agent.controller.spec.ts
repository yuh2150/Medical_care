import { ConfigService } from '@nestjs/config';
import { HttpException, ServiceUnavailableException } from '@nestjs/common';
import { AssistantAgentController } from './assistant-agent.controller';

describe('Agent orchestration gateway', () => {
  afterEach(() => jest.restoreAllMocks());
  it('fails closed until explicitly configured', async () => {
    await expect(new AssistantAgentController(new ConfigService({})).chat('Bearer verified', {}))
      .rejects.toBeInstanceOf(ServiceUnavailableException);
  });
  it('forwards only to configured agent and disables redirects', async () => {
    const fetchMock = jest.spyOn(global, 'fetch').mockResolvedValue(new Response(
      JSON.stringify({ message: 'Need confirmation', requires_confirmation: true }), { status: 200 }));
    const controller = new AssistantAgentController(new ConfigService({ CARE_AGENT_ORIGIN: 'https://agent.test' }));
    const result: unknown = await controller.chat('Bearer verified', { message: 'hello' });
    expect(result).toEqual({ message: 'Need confirmation', requires_confirmation: true });
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('https://agent.test/api/v1/agent/chat');
    expect(options?.redirect).toBe('error');
    expect(options?.headers).toEqual({ Authorization: 'Bearer verified', 'Content-Type': 'application/json' });
  });
  it('does not retry an ambiguous confirmation outcome or expose upstream data', async () => {
    const fetchMock = jest.spyOn(global, 'fetch').mockRejectedValue(new Error('secret-body'));
    const controller = new AssistantAgentController(new ConfigService({ CARE_AGENT_ORIGIN: 'https://agent.test' }));
    await expect(controller.confirm('Bearer verified', { confirmation_id: 'opaque', confirmed: true }))
      .rejects.toBeInstanceOf(HttpException);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
  it('rejects non-TLS production transport', async () => {
    const controller = new AssistantAgentController(new ConfigService({
      CARE_AGENT_ORIGIN: 'http://localhost:8010', NODE_ENV: 'production',
    }));
    await expect(controller.chat('Bearer verified', {})).rejects.toBeInstanceOf(ServiceUnavailableException);
  });
});
