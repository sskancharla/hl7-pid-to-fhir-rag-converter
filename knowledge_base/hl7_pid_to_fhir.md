# HL7 v2 PID to FHIR R4 Patient mappings

Only the following mappings are supported. Values use HL7 v2 field and component positions.

## PID-3 to Patient.identifier

PID-3 is the patient identifier list. Map the first PID-3 identifier value to the FHIR R4 `Patient.identifier[0].value` field.

## PID-5 to Patient.name

PID-5 is the patient name. PID-5.1 is the family name and PID-5.2 is the given name. Map them to `Patient.name[0].family` and `Patient.name[0].given[0]`.

## PID-7 to Patient.birthDate

PID-7 is the date of birth. Map an eight-digit value in `YYYYMMDD` format to the FHIR R4 `Patient.birthDate` field in `YYYY-MM-DD` format.

## PID-8 to Patient.gender

PID-8 is administrative sex. Map `M` to `male`, `F` to `female`, `O` to `other`, and `U` to `unknown` in the FHIR R4 `Patient.gender` field.
