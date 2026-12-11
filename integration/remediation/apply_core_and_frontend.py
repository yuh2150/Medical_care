"""Apply bounded P0/P1 integration changes to the existing Core/FE checkout."""
from pathlib import Path

ROOT = Path(r"D:\Project\MedicalCare")


def edit(relative, old, new):
    path = ROOT / relative
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise RuntimeError(f"Source anchor changed: {path}: {old[:70]}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def add(relative, text):
    path = ROOT / relative
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


# Defense in depth: direct Core calls cannot bypass the Care service's clinical gate.
service = "medicalcare-core/src/modules/assistant/assistant.service.ts"
edit(service, "import { AssistantRepository }", "import { ConfigService } from '@nestjs/config';\nimport { AssistantRepository }")
edit(service, "  NotFoundException,", "  NotFoundException,\n  ServiceUnavailableException,")
edit(service, "    private readonly plans: PlansService,", "    private readonly plans: PlansService,\n    private readonly config: ConfigService = new ConfigService(),")
edit(service, "        actor.role === UserRole.DOCTOR ||\n        actor.role === UserRole.ADMIN,", "        (this.clinicalEnabled() && (actor.role === UserRole.DOCTOR || actor.role === UserRole.ADMIN)),")
edit(service, "  private clinician(actor: AuthenticatedUser) {", "  private clinicalEnabled() {\n    return this.config.get<string>('ASSISTANT_CLINICAL_ENABLED') === 'true';\n  }\n  private clinician(actor: AuthenticatedUser) {")
edit(service, "    const tool = dto.tool;", "    const tool = dto.tool;\n    if ((CLINICAL_TOOLS.includes(tool as (typeof CLINICAL_TOOLS)[number]) || tool === 'recommend_health_screening') && !this.clinicalEnabled())\n      throw new ServiceUnavailableException('Clinical features are disabled pending independent review');")
edit(service, "  async run(dto: AssistantRunDto, actor: AuthenticatedUser): Promise<unknown> {", "  async run(dto: AssistantRunDto, actor: AuthenticatedUser, idempotencyKey?: string): Promise<unknown> {")
edit(service, "          reason: dto.reason,\n        },\n        actor,", "          reason: dto.reason,\n        },\n        actor,\n        idempotencyKey,")
controller = "medicalcare-core/src/modules/assistant/assistant.controller.ts"
edit(controller, "  Get,", "  Get,\n  Headers,")
edit(controller, "    return this.service.run(dto, actor);", "    return this.service.run(dto, actor, idempotencyKey);")
edit(controller, "  @Post('run') run(\n    @Body() dto: AssistantRunDto,", "  @Post('run') run(\n    @Headers('idempotency-key') idempotencyKey: string | undefined,\n    @Body() dto: AssistantRunDto,")

# Appointment creation records its actor-bound key in the SAME reservation transaction.
schema = "medicalcare-core/src/modules/appointments/schemas/appointment.schema.ts"
edit(schema, "export class Appointment {", "export class Appointment {\n  @Prop({ select: false }) bookingRequestKey?: string;\n  @Prop({ select: false }) bookingRequestHash?: string;")
edit(schema, "AppointmentSchema.index({ createdAt: -1, _id: 1 });", "AppointmentSchema.index({ bookingRequestKey: 1 }, { unique: true, sparse: true, name: 'appointment_booking_request_unique' });\nAppointmentSchema.index({ createdAt: -1, _id: 1 });")
repository = "medicalcare-core/src/modules/appointments/repositories/appointments.repository.ts"
edit(repository, "  async findPage(query: CollectionQueryDto) {", "  findByBookingRequest(key: string) {\n    return this.appointmentModel.findOne({ bookingRequestKey: key }).select('+bookingRequestHash +bookingRequestKey').exec();\n  }\n\n  async findPage(query: CollectionQueryDto) {")
appointments = "medicalcare-core/src/modules/appointments/appointments.service.ts"
edit(appointments, "import { assertFutureSlot, dateOnly }", "import { createHash } from 'node:crypto';\nimport { assertFutureSlot, dateOnly }")
edit(appointments, "    createDto: CreateAppointmentDto,\n    actor: AuthenticatedUser,", "    createDto: CreateAppointmentDto,\n    actor: AuthenticatedUser,\n    idempotencyKey?: string,")
edit(appointments, "    assertFutureSlot(createDto.date, createDto.timeSlot);", """    let requestKey: string | undefined;
    let requestHash: string | undefined;
    const replay = async () => {
      if (!requestKey) return null;
      const prior = await this.appointmentsRepository.findByBookingRequest(requestKey);
      if (!prior) return null;
      if (prior.bookingRequestHash !== requestHash) throw new ConflictException('Idempotency key payload mismatch');
      return this.toCreatedResponseDto(prior);
    };
    if (idempotencyKey !== undefined) {
      if (!/^[A-Za-z0-9_-]{16,128}$/.test(idempotencyKey)) throw new BadRequestException('Invalid Idempotency-Key');
      requestKey = createHash('sha256').update(actor.id + '\\0' + idempotencyKey).digest('hex');
      requestHash = createHash('sha256').update(JSON.stringify({
        customerId, doctorId: createDto.doctorId, planId: createDto.planId,
        date: createDto.date, timeSlot: createDto.timeSlot, reason: createDto.reason ?? null,
      })).digest('hex');
      const receipt = await replay();
      if (receipt) return receipt;
    }
    assertFutureSlot(createDto.date, createDto.timeSlot);""")
edit(appointments, "    if (conflictingAppointments.length > 0) {\n      throw new ConflictException('Time slot is already booked');", "    if (conflictingAppointments.length > 0) {\n      const receipt = await replay();\n      if (receipt) return receipt;\n      throw new ConflictException('Time slot is already booked');")
edit(appointments, "        appointment = await this.appointmentsRepository.create(\n          appointmentDto,\n          session,\n        );", """        appointment = await this.appointmentsRepository.create(
          appointmentDto,
          session,
        );
        if (requestKey) {
          appointment.bookingRequestKey = requestKey;
          appointment.bookingRequestHash = requestHash;
          await appointment.save({ session });
        }""")
edit(appointments, "      if (this.isDuplicateKeyError(error)) {\n        throw new ConflictException('Time slot is already booked');", "      if (this.isDuplicateKeyError(error)) {\n        const receipt = await replay();\n        if (receipt) return receipt;\n        throw new ConflictException('Time slot is already booked');")

# Existing clinical consent tests opt in ONLY in the isolated test environment.
unit = "medicalcare-core/src/modules/assistant/assistant.service.spec.ts"
edit(unit, "import { AssistantService }", "import { ConfigService } from '@nestjs/config';\nimport { AssistantService }")
edit(unit, "      {} as PlansService,", "      {} as PlansService,\n      new ConfigService({ ASSISTANT_CLINICAL_ENABLED: 'true' }),")
e2e = "medicalcare-core/test/assistant.e2e-spec.ts"
edit(e2e, "    process.env.NODE_ENV = 'test';", "    process.env.NODE_ENV = 'test';\n    process.env.ASSISTANT_CLINICAL_ENABLED = 'true'; // isolated consent/review fixtures only")

# Replace the broken legacy chat page with its already-integrated panels, using existing layout.
page = ROOT / "medicalcare-client/src/components/pages/AIAssistantPage.tsx"
page.write_text("""'use client';
import { CareAgentPanel } from './CareAgentPanel';
import { AssistantToolsPanel } from './AssistantToolsPanel';
import { Breadcrumb, Container, Section } from '@/components/ui/Layout';

export function AIAssistantPage() {
  return <>
    <Section padding="xl"><Container>
      <Breadcrumb items={[{ label: 'Trang chủ', href: '/' }, { label: 'Trợ lý khám bệnh', href: '#' }]} />
      <h1 className="my-6 text-3xl font-bold">Trợ lý khám bệnh</h1>
      <p className="mb-6">Tìm bác sĩ, quản lý lịch hẹn và xem thông tin sức khỏe đã ghi nhận. Các chức năng chẩn đoán, phân tích ảnh và giọng nói chưa được mở.</p>
      <CareAgentPanel />
      <AssistantToolsPanel />
    </Container></Section>
  </>;
}
""", encoding="utf-8")
widget = ROOT / "medicalcare-client/src/components/ui/ChatWidget.tsx"
widget.write_text("""'use client';
import { useState } from 'react';
import { Bot, X } from 'lucide-react';
import Link from 'next/link';
import { CareAgentPanel } from '@/components/pages/CareAgentPanel';

export function ChatWidget() {
  const [open, setOpen] = useState(false);
  return <aside className="fixed bottom-5 right-5 z-50">
    {open && <div className="mb-3 max-h-[80vh] w-[min(28rem,92vw)] overflow-auto rounded-2xl border bg-white p-4 shadow-xl">
      <button type="button" aria-label="Đóng trợ lý" onClick={() => setOpen(false)} className="float-right p-2"><X size={18} /></button>
      <CareAgentPanel />
      <Link href="/ai-assistant" className="mt-3 block text-blue-700 underline">Chọn bác sĩ và quản lý lịch khám</Link>
    </div>}
    <button type="button" aria-label="Mở trợ lý khám bệnh" aria-expanded={open} onClick={() => setOpen(!open)}
      className="rounded-full bg-blue-700 p-4 text-white shadow-lg"><Bot /></button>
  </aside>;
}
""", encoding="utf-8")
config = "medicalcare-client/next.config.ts"
text = (ROOT / config).read_text(encoding="utf-8")
text = '\n'.join(line for line in text.splitlines() if not any(marker in line for marker in (
    'const assistant =', "...['chat', 'upload'", "source: '/uploads/",
))) + '\n'
(ROOT / config).write_text(text, encoding="utf-8")
print("Applied Core clinical gate, transaction-bound booking key and supported FE chat contract.")
