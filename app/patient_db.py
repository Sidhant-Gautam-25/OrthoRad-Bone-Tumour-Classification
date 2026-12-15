"""
app/patient_db.py
SQLite-based patient database using SQLAlchemy.
Stores patient info and all scan records linked to each patient.
"""
import datetime
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column, DateTime, Float, Integer, JSON, String, Text, create_engine, text
)
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)
Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class Patient(Base):
    __tablename__ = "patients"

    patient_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    hospital_id = Column(String(50), nullable=True, index=True)
    full_name = Column(String(150), nullable=False)
    date_of_birth = Column(String(20), nullable=True)
    age = Column(Integer, nullable=True)
    sex = Column(String(20), nullable=True)
    contact_number = Column(String(30), nullable=True)
    email = Column(String(100), nullable=True)
    referring_doctor = Column(String(100), nullable=True)
    hospital_name = Column(String(150), nullable=True)
    medical_history = Column(Text, nullable=True)
    known_allergies = Column(Text, nullable=True)
    current_medications = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)


class ScanRecord(Base):
    __tablename__ = "scan_records"

    record_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String(36), nullable=False, index=True)
    scan_date = Column(DateTime, default=datetime.datetime.utcnow)
    scan_type = Column(String(50), default="X-ray")
    image_filename = Column(String(200), nullable=True)
    predicted_class = Column(String(50), nullable=True)
    confidence_normal = Column(Float, nullable=True)
    confidence_benign = Column(Float, nullable=True)
    confidence_malignant = Column(Float, nullable=True)
    model_used = Column(String(100), nullable=True)
    processing_time_ms = Column(Float, nullable=True)
    doctor_notes = Column(Text, nullable=True)
    raw_scores = Column(Text, nullable=True)  # JSON string
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


# ---------------------------------------------------------------------------
# Database Manager
# ---------------------------------------------------------------------------

class PatientDatabase:
    """Manages all patient and scan record operations."""

    def __init__(self, db_path: str = "outputs/patients.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        logger.info(f"Patient database initialized at {db_path}")

    # ── Patient CRUD ──────────────────────────────────────────────────────

    def create_patient(self, data: Dict[str, Any]) -> str:
        """Create a new patient record. Returns the generated patient_id."""
        with self.Session() as sess:
            patient = Patient(
                patient_id=str(uuid.uuid4()),
                full_name=data.get("full_name", "Unknown"),
                hospital_id=data.get("hospital_id", ""),
                date_of_birth=data.get("date_of_birth", ""),
                age=data.get("age"),
                sex=data.get("sex", ""),
                contact_number=data.get("contact_number", ""),
                email=data.get("email", ""),
                referring_doctor=data.get("referring_doctor", ""),
                hospital_name=data.get("hospital_name", ""),
                medical_history=data.get("medical_history", ""),
                known_allergies=data.get("known_allergies", ""),
                current_medications=data.get("current_medications", ""),
            )
            sess.add(patient)
            sess.commit()
            return patient.patient_id

    def get_patient(self, patient_id: str) -> Optional[Dict]:
        with self.Session() as sess:
            p = sess.get(Patient, patient_id)
            return self._patient_to_dict(p) if p else None

    def search_patients(self, query: str = "") -> List[Dict]:
        with self.Session() as sess:
            q = sess.query(Patient)
            if query.strip():
                pattern = f"%{query.strip()}%"
                q = q.filter(
                    (Patient.full_name.ilike(pattern))
                    | (Patient.hospital_id.ilike(pattern))
                    | (Patient.contact_number.ilike(pattern))
                )
            patients = q.order_by(Patient.created_at.desc()).all()
            return [self._patient_to_dict(p) for p in patients]

    def get_all_patients(self) -> List[Dict]:
        return self.search_patients("")

    def update_patient(self, patient_id: str, data: Dict) -> bool:
        with self.Session() as sess:
            p = sess.get(Patient, patient_id)
            if not p:
                return False
            for key, val in data.items():
                if hasattr(p, key):
                    setattr(p, key, val)
            p.updated_at = datetime.datetime.utcnow()
            sess.commit()
            return True

    def delete_patient(self, patient_id: str) -> bool:
        with self.Session() as sess:
            p = sess.get(Patient, patient_id)
            if not p:
                return False
            # Delete associated scan records first
            sess.query(ScanRecord).filter(ScanRecord.patient_id == patient_id).delete()
            sess.delete(p)
            sess.commit()
            return True

    # ── Scan Records ──────────────────────────────────────────────────────

    def save_scan(self, patient_id: str, scan_data: Dict) -> str:
        """Save a scan result for a patient. Returns record_id."""
        with self.Session() as sess:
            record = ScanRecord(
                record_id=str(uuid.uuid4()),
                patient_id=patient_id,
                scan_type=scan_data.get("scan_type", "X-ray"),
                image_filename=scan_data.get("image_filename", ""),
                predicted_class=scan_data.get("predicted_class", ""),
                confidence_normal=scan_data.get("confidence_normal"),
                confidence_benign=scan_data.get("confidence_benign"),
                confidence_malignant=scan_data.get("confidence_malignant"),
                model_used=scan_data.get("model_used", ""),
                processing_time_ms=scan_data.get("processing_time_ms"),
                doctor_notes=scan_data.get("doctor_notes", ""),
                raw_scores=json.dumps(scan_data.get("raw_scores", {})),
            )
            sess.add(record)
            sess.commit()
            return record.record_id

    def get_scans_for_patient(self, patient_id: str) -> List[Dict]:
        with self.Session() as sess:
            records = (
                sess.query(ScanRecord)
                .filter(ScanRecord.patient_id == patient_id)
                .order_by(ScanRecord.scan_date.desc())
                .all()
            )
            return [self._scan_to_dict(r) for r in records]

    def get_recent_scans(self, limit: int = 10) -> List[Dict]:
        with self.Session() as sess:
            records = (
                sess.query(ScanRecord)
                .order_by(ScanRecord.scan_date.desc())
                .limit(limit)
                .all()
            )
            return [self._scan_to_dict(r) for r in records]

    def update_doctor_notes(self, record_id: str, notes: str) -> bool:
        with self.Session() as sess:
            r = sess.get(ScanRecord, record_id)
            if not r:
                return False
            r.doctor_notes = notes
            sess.commit()
            return True

    # ── Statistics ────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self.Session() as sess:
            total_patients = sess.query(Patient).count()
            total_scans = sess.query(ScanRecord).count()
            normal = sess.query(ScanRecord).filter(ScanRecord.predicted_class == "normal").count()
            benign = sess.query(ScanRecord).filter(ScanRecord.predicted_class == "benign").count()
            malignant = sess.query(ScanRecord).filter(ScanRecord.predicted_class == "malignant").count()
            return {
                "total_patients": total_patients,
                "total_scans": total_scans,
                "normal": normal,
                "benign": benign,
                "malignant": malignant,
            }

    # ── Serializers ───────────────────────────────────────────────────────

    @staticmethod
    def _patient_to_dict(p: Patient) -> Dict:
        return {
            "patient_id": p.patient_id,
            "hospital_id": p.hospital_id,
            "full_name": p.full_name,
            "date_of_birth": p.date_of_birth,
            "age": p.age,
            "sex": p.sex,
            "contact_number": p.contact_number,
            "email": p.email,
            "referring_doctor": p.referring_doctor,
            "hospital_name": p.hospital_name,
            "medical_history": p.medical_history,
            "known_allergies": p.known_allergies,
            "current_medications": p.current_medications,
            "created_at": str(p.created_at),
            "updated_at": str(p.updated_at),
        }

    @staticmethod
    def _scan_to_dict(r: ScanRecord) -> Dict:
        return {
            "record_id": r.record_id,
            "patient_id": r.patient_id,
            "scan_date": str(r.scan_date),
            "scan_type": r.scan_type,
            "image_filename": r.image_filename,
            "predicted_class": r.predicted_class,
            "confidence_normal": r.confidence_normal,
            "confidence_benign": r.confidence_benign,
            "confidence_malignant": r.confidence_malignant,
            "model_used": r.model_used,
            "processing_time_ms": r.processing_time_ms,
            "doctor_notes": r.doctor_notes,
            "raw_scores": json.loads(r.raw_scores) if r.raw_scores else {},
            "created_at": str(r.created_at),
        }
