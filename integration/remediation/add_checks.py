from pathlib import Path

ROOT = Path(r"D:\Project\MedicalCare")
core = ROOT / "medicalcare-core"
client = ROOT / "medicalcare-client"

for repo, commands, services in [
    (core, ["npm run typecheck", "npm run lint", "npm test -- --runInBand", "npm run test:e2e", "npm run build"],
     "    services:\n      redis:\n        image: redis:7-alpine\n        ports: ['6379:6379']\n"),
    (client, ["npm run typecheck", "npm run lint", "npm test", "npm run build"], ""),
]:
    path = repo / ".github/workflows/ci.yml"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = "\n".join("      - run: " + command for command in commands)
    text = """name: Application CI
on:
  pull_request:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  validate:
    runs-on: ubuntu-latest
""" + services + """    env:
      MONGOMS_DISABLE_POSTINSTALL: 'true'
      NEXT_TELEMETRY_DISABLED: '1'
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: '24.23.0'
          cache: npm
      - run: npm ci
""" + steps + "\n"
    path.write_text(text, encoding="utf-8")

service = core / "src/modules/assistant/assistant.service.ts"
text = service.read_text(encoding="utf-8")
text = text.replace("    return ALL_TOOLS.filter(\n", "    return ALL_TOOLS.filter(tool => tool !== 'recommend_health_screening' || this.clinicalEnabled()).filter(\n", 1)
text = text.replace("      const routes = await this.repo.specialtyRoutes();", "      const routes = this.clinicalEnabled() ? await this.repo.specialtyRoutes() : [];")
service.write_text(text, encoding="utf-8")

appointments = core / "src/modules/appointments/appointments.service.ts"
text = appointments.read_text(encoding="utf-8")
old = """    } catch (error: unknown) {
      if (this.isDuplicateKeyError(error)) {
        const receipt = await replay();
        if (receipt) return receipt;
        throw new ConflictException('Time slot is already booked');
"""
new = """    } catch (error: unknown) {
      // A concurrent request may have committed before this transaction observed a reserved slot.
      const receipt = await replay();
      if (receipt) return receipt;
      if (this.isDuplicateKeyError(error)) {
        throw new ConflictException('Time slot is already booked');
"""
if text.count(old) != 1:
    raise RuntimeError("Appointment replay anchor changed")
appointments.write_text(text.replace(old, new), encoding="utf-8")

unit = core / "src/modules/assistant/assistant.service.spec.ts"
text = unit.read_text(encoding="utf-8")
anchor = "  it('does not expose clinical tools to customers', () => {"
case = """  it('keeps clinical tools disabled even for an admin without explicit approval configuration', async () => {
    const closed = new AssistantService(repo as unknown as AssistantRepository, {} as AssistantEvidenceService,
      appointments as unknown as AppointmentsService, {} as DoctorsService, {} as SpecialistsService, {} as PlansService,
      new ConfigService());
    const admin = { ...actor, role: UserRole.ADMIN };
    expect(closed.catalog(admin).some(item => item.group === 'clinical')).toBe(false);
    await expect(closed.run({ tool: 'draft_clinical_note' }, admin)).rejects.toThrow('Clinical features are disabled');
  });
"""
if text.count(anchor) != 1:
    raise RuntimeError("Test anchor changed")
unit.write_text(text.replace(anchor, case + anchor), encoding="utf-8")
print("Added per-repository CI and clinical gate regression; tightened concurrent booking replay.")
