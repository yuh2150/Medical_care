{{- define "medicalcare.name" -}}
{{- .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "medicalcare.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "medicalcare.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "medicalcare.labels" -}}
app.kubernetes.io/name: {{ include "medicalcare.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}
