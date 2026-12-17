from datetime import date, datetime
from typing import Annotated, Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

Text = Annotated[str, Field(max_length=2000)]
Short = Annotated[str, Field(max_length=200)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Experience(Schema):
    type: Literal["job", "internship", "freelance", "project"]
    title: Short = ""
    company: Short = ""
    start_date: Short = Field(default="", validation_alias=AliasChoices("start_date", "startDate"))
    end_date: Short = Field(default="", validation_alias=AliasChoices("end_date", "endDate"))
    description: Text = ""
    tech: list[Short] = Field(default_factory=list, max_length=100)


class Education(Schema):
    degree: Short = ""
    institution: Short = ""
    year: Short = ""


class CV(Schema):
    name: Short = ""
    email: Short = ""
    phone: list[Short] = Field(default_factory=list, max_length=10)
    location: Short = ""
    summary: Text = ""
    skills: list[Short] = Field(default_factory=list, max_length=100)
    experience: list[Experience] = Field(default_factory=list, max_length=50)
    education: list[Education] = Field(default_factory=list, max_length=20)
    languages: list[Short] = Field(default_factory=list, max_length=20)
    certifications: list[Short] = Field(default_factory=list, max_length=30)
    references: list[Short] = Field(default_factory=list, max_length=20)


class Preferences(Schema):
    locations: list[Short] = Field(default_factory=list, max_length=10)
    workplace: Literal["any", "remote", "office", "hybrid"] = "any"
    minimum_salary: int | None = Field(default=None, ge=0, le=10_000_000)
    exclude_confirmed_requirement_gaps: bool = False


class MatchRequest(Schema):
    cv: CV
    preferences: Preferences = Field(default_factory=Preferences)


class Job(Schema):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    job_id: Short
    job_title: Short
    company: Short = ""
    location: Short = ""
    salary_range: Short = ""
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    deadline: date
    description: Text = ""
    skills: list[Short] = Field(default_factory=list, max_length=100)
    required_years: float | None = Field(default=None, ge=0, le=60)
    degree_level: int | None = Field(default=None, ge=1, le=6)
    degree_fields: list[Short] = Field(default_factory=list, max_length=20)
    education_requirements: Text = ""
    workplace: Literal["remote", "office", "hybrid", "unknown"] = "unknown"
    nature: Short = ""
    sector: Short = ""
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"] = "unknown"


class EncoderSpec(Schema):
    model_name: str
    fingerprint: str
    dimension: int = Field(ge=1, le=2048)
    text_version: Literal["structured-v1", "structured-v2"] = "structured-v1"
    token_window: int = Field(default=96, ge=8, le=512)
    max_chunks: int = Field(default=8, ge=1, le=16)
    query_prefix: Short = ""
    passage_prefix: Short = ""


class FileDigest(Schema):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(ge=1, le=64 * 1024 * 1024)


class Manifest(Schema):
    schema_version: Literal[1] = 1
    build_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    built_at: datetime
    jobs_count: int = Field(ge=1, le=20_000)
    encoder: EncoderSpec
    files: dict[str, FileDigest]


class SnapshotPointer(Schema):
    schema_version: Literal[1] = 1
    build_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    url: str = Field(max_length=2000)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(ge=1, le=64 * 1024 * 1024)


class Match(Schema):
    job_id: str
    job_title: str
    company: str
    location: str
    salary_range: str
    deadline: date
    final_score: float
    breakdown: dict[str, float | None]
    matched_skills: list[str]
    missing_skills: list[str]
    uncertainties: list[str]
    requirement_gaps: list[str]


class MatchResponse(Schema):
    matches: list[Match]
    total_indexed: int
    total_eligible: int
    candidates_ranked: int
    snapshot_version: str
    score_version: Literal["rules-v1", "rules-v2", "ltr-v2"] = "rules-v2"
    warnings: list[str] = Field(default_factory=list)


class AdviceRequest(Schema):
    cv: CV
    job_id: Short
    language: Literal["en", "bn"] = "en"


class MatchAdvice(Schema):
    job_id: Short
    language: Literal["en", "bn"]
    fit_summary: Text
    strengths: list[Short] = Field(default_factory=list, max_length=8)
    cv_improvements: list[Text] = Field(default_factory=list, max_length=6)
    skill_roadmap: list[Text] = Field(default_factory=list, max_length=6)
    disclaimer: Short = "Advice is generated from your profile and the listing; never add unverified skills to your CV."


SavedJobStatus = Literal["saved", "applied", "interviewing", "offer", "rejected"]


class SavedProfilePayload(Schema):
    cv: CV
    preferences: Preferences = Field(default_factory=Preferences)


class SavedProfileResponse(Schema):
    cv: CV
    preferences: Preferences
    updated_at: datetime | None = None


class SaveJobRequest(Schema):
    job_id: Short
    job_title: Short
    company: Short = ""
    location: Short = ""
    salary_range: Short = ""
    deadline: date | None = None
    match_score: float | None = Field(default=None, ge=0, le=100)
    status: SavedJobStatus = "saved"
    notes: Text = ""


class UpdateSavedJobRequest(Schema):
    status: SavedJobStatus | None = None
    notes: Text | None = None


class SavedJobRecord(Schema):
    job_id: Short
    job_title: Short
    company: Short = ""
    location: Short = ""
    salary_range: Short = ""
    deadline: date | None = None
    match_score: float | None = None
    status: SavedJobStatus = "saved"
    notes: Text = ""
    updated_at: datetime | None = None
