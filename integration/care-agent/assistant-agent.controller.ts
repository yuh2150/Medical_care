import {
  Body, Controller, Delete, Get, Headers, HttpException, Param, Post,
  ServiceUnavailableException, UseGuards,
} from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { ApiBearerAuth, ApiTags } from '@nestjs/swagger';
import { JwtAuthGuard } from '../auth/guards/jwt-auth.guard';

/** Additive authenticated gateway. Existing assistant/business contracts are unchanged. */
@ApiTags('Agent orchestration')
@ApiBearerAuth('JWT-auth')
@UseGuards(JwtAuthGuard)
@Controller('assistant/agent')
export class AssistantAgentController {
  constructor(private readonly config: ConfigService) {}

  private async forward(method: string, path: string, authorization?: string, body?: unknown) {
    const configured = this.config.get<string>('CARE_AGENT_ORIGIN');
    if (!configured) throw new ServiceUnavailableException('Agent orchestration is not configured');
    const origin = new URL(configured);
    const local = this.config.get<string>('NODE_ENV') !== 'production' &&
      ['localhost', '127.0.0.1', 'care-agent'].includes(origin.hostname);
    if ((origin.protocol !== 'https:' && !(local && origin.protocol === 'http:')) ||
      origin.username || origin.password || origin.search || origin.hash || origin.pathname !== '/')
      throw new ServiceUnavailableException('Agent requires a trusted HTTPS origin');
    try {
      const response = await fetch(origin.origin + '/api/v1/agent' + path, {
        method, redirect: 'error', signal: AbortSignal.timeout(25000),
        headers: { Authorization: authorization || '', 'Content-Type': 'application/json' },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      });
      if (response.status === 204) return;
      const data: unknown = await response.json();
      if (!response.ok) throw new HttpException('Agent request failed; reload state before retrying a write',
        [400, 401, 403, 404, 409, 422, 429, 503, 504].includes(response.status) ? response.status : 502);
      return data;
    } catch (error) {
      if (error instanceof HttpException) throw error;
      throw new HttpException('Agent unavailable; check appointment state before submitting again', 502);
    }
  }
  @Post('chat') chat(@Headers('authorization') auth: string, @Body() body: Record<string, unknown>) {
    return this.forward('POST', '/chat', auth, body);
  }
  @Post('confirm') confirm(@Headers('authorization') auth: string, @Body() body: Record<string, unknown>) {
    return this.forward('POST', '/confirm', auth, body);
  }
  @Get('conversations/:id') conversation(@Headers('authorization') auth: string, @Param('id') id: string) {
    return this.forward('GET', '/conversations/' + encodeURIComponent(id), auth);
  }
  @Delete('conversations/:id') remove(@Headers('authorization') auth: string, @Param('id') id: string) {
    return this.forward('DELETE', '/conversations/' + encodeURIComponent(id), auth);
  }
  @Get('reviews') reviews(@Headers('authorization') auth: string) {
    return this.forward('GET', '/reviews', auth);
  }
  @Post('reviews/:id/decision') decide(@Headers('authorization') auth: string, @Param('id') id: string,
    @Body() body: Record<string, unknown>) {
    return this.forward('POST', '/reviews/' + encodeURIComponent(id) + '/decision', auth, body);
  }
}
