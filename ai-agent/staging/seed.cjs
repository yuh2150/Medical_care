// Only synthetic fixtures in the isolated Compose database. Never reads a host .env.
require('reflect-metadata');
const mongoose = require('mongoose');
const fs = require('node:fs');
const crypto = require('node:crypto');

(async () => {
  if (process.env.STAGING_ISOLATED !== 'true' ||
      process.env.MONGO_URI !== 'mongodb://mongo:27017/medicalcare_staging?replicaSet=stagingrs0')
    throw new Error('Refusing fixture writes outside isolated staging');
  await mongoose.connect(process.env.MONGO_URI);
  const schema = (file, name) => require('/app/dist/modules/' + file)[name + 'Schema'];
  const User = mongoose.model('User', schema('users/schemas/user.schema', 'User'));
  const Specialist = mongoose.model('Specialist', schema('specialists/schemas/specialist.schema', 'Specialist'));
  const Doctor = mongoose.model('Doctor', schema('doctors/schemas/doctor.schema', 'Doctor'));
  const Plan = mongoose.model('Plan', schema('plans/schemas/plan.schema', 'Plan'));
  const suffix = crypto.randomBytes(6).toString('hex');
  const users = {};
  for (const [name, role] of [['patient', 'customer'], ['other', 'customer'], ['doctor', 'doctor'], ['admin', 'admin']]) {
    const email = `staging-${name}-${suffix}@example.invalid`;
    const user = await User.create({ name: 'STAGING ' + name, email,
      phone: '+849' + crypto.randomInt(100000000, 999999999),
      password: process.env.STAGING_FIXTURE_PASSWORD, role, status: 'active' });
    users[name] = { id: String(user._id), email };
  }
  const specialty = await Specialist.create({ name: 'STAGING test specialty ' + suffix });
  const doctor = await Doctor.create({ name: 'STAGING Test Doctor ' + suffix, specialtyId: specialty._id,
    academicTitle: 'Bác sĩ', academicDegree: 'Bác sĩ Y khoa', status: 'active' });
  const date = new Date(Date.now() + 10 * 86400000).toISOString().slice(0, 10);
  const plan = await Plan.create({ doctorId: doctor._id, date: new Date(date), timeSlots: [
    { time: '09:00-10:00', isBooked: false }, { time: '10:00-11:00', isBooked: false },
    { time: '11:00-12:00', isBooked: false },
  ] });
  const result = { database: 'medicalcare_staging', users, doctorId: String(doctor._id),
    specialtyId: String(specialty._id), planId: String(plan._id), doctorName: doctor.name, date };
  fs.writeFileSync('/tmp/staging-fixtures.json', JSON.stringify(result), { mode: 0o600 });
  console.log(JSON.stringify(result)); // No passwords, tokens or actual patient data.
  await mongoose.disconnect();
})().catch(e => { console.error('Staging seed failed: ' + e.name); process.exitCode = 1; });
