"""Request body models for export and export-case endpoints."""

from pydantic import BaseModel, Field, conlist, constr, model_validator
from pydantic.json_schema import SkipJsonSchema

from frigate.record.export import ChaptersEnum, ExportStreamEnum, PlaybackSourceEnum

MAX_BATCH_EXPORT_ITEMS = 50


class BatchExportItem(BaseModel):
    camera: str = Field(title="Camera name")
    start_time: float = Field(title="Start time")
    end_time: float = Field(title="End time")
    image_path: str | None = Field(
        default=None,
        title="Existing thumbnail path",
        description="Optional existing image to use as the export thumbnail",
    )
    friendly_name: str | None = Field(
        default=None,
        title="Friendly name",
        max_length=256,
        description="Optional friendly name for this specific export item",
    )
    client_item_id: str | None = Field(
        default=None,
        title="Client item ID",
        max_length=128,
        description="Optional opaque client identifier echoed back in results",
    )


class BatchExportBody(BaseModel):
    items: list[BatchExportItem] = Field(
        title="Items",
        min_length=1,
        max_length=MAX_BATCH_EXPORT_ITEMS,
        description="List of export items. Each item has its own camera and time range.",
    )
    export_case_id: str | None = Field(
        default=None,
        title="Export case ID",
        max_length=30,
        description=(
            "Existing export case ID to assign all exports to. Attaching to an "
            "existing case is temporarily admin-only until case-level ACLs exist."
        ),
    )
    new_case_name: str | None = Field(
        default=None,
        title="New case name",
        max_length=100,
        description="Name of a new export case to create when export_case_id is omitted",
    )
    new_case_description: str | None = Field(
        default=None,
        title="New case description",
        description="Optional description for a newly created export case",
    )
    stream: ExportStreamEnum = Field(
        default=ExportStreamEnum.auto,
        title="Recorded stream to export",
        description=(
            "Which recorded stream every item in the batch is exported "
            "from. 'auto' uses the merged timeline, preferring the main "
            "stream and falling back to the sub stream where main has "
            "aged out. 'main' or 'sub' pins the exports to that stream."
        ),
    )

    @model_validator(mode="after")
    def validate_case_target(self) -> "BatchExportBody":
        for item in self.items:
            if item.end_time <= item.start_time:
                raise ValueError("end_time must be after start_time")
        return self


class ExportBulkDeleteBody(BaseModel):
    """Request body for bulk deleting exports."""

    ids: conlist(constr(min_length=1), min_length=1)


class ExportBulkReassignBody(BaseModel):
    """Request body for bulk reassigning exports to a case."""

    ids: conlist(constr(min_length=1), min_length=1)
    export_case_id: str | None = Field(
        default=None,
        max_length=30,
        description="Case ID to assign to, or null to unassign from current case",
    )


class ExportCaseCreateBody(BaseModel):
    """Request body for creating a new export case."""

    name: str = Field(max_length=100, description="Friendly name of the export case")
    description: str | None = Field(
        default=None, description="Optional description of the export case"
    )


class ExportCaseUpdateBody(BaseModel):
    """Request body for updating an existing export case."""

    name: str | None = Field(
        default=None,
        max_length=100,
        description="Updated friendly name of the export case",
    )
    description: str | None = Field(
        default=None, description="Updated description of the export case"
    )


def _export_case_id_field():
    return Field(
        default=None,
        title="Export case ID",
        max_length=30,
        description="ID of the export case to assign this export to",
    )


class ExportRecordingsBody(BaseModel):
    source: PlaybackSourceEnum = Field(
        default=PlaybackSourceEnum.recordings, title="Playback source"
    )
    name: str | None = Field(title="Friendly name", default=None, max_length=256)
    image_path: str | SkipJsonSchema[None] = None
    export_case_id: str | None = _export_case_id_field()
    chapters: ChaptersEnum | None = Field(
        default=None,
        title="Chapter mode",
        description=(
            "Optional chapter metadata to embed in the export. When omitted, "
            "the camera's configured export chapter mode is used."
        ),
    )
    stream: ExportStreamEnum = Field(
        default=ExportStreamEnum.auto,
        title="Recorded stream to export",
        description=(
            "Which recorded stream to export. 'auto' uses the merged "
            "timeline, preferring the main stream and falling back to the "
            "sub stream where main has aged out. 'main' or 'sub' pins the "
            "export to that stream alone."
        ),
    )


class ExportRecordingsCustomBody(BaseModel):
    source: PlaybackSourceEnum = Field(
        default=PlaybackSourceEnum.recordings, title="Playback source"
    )
    name: str = Field(title="Friendly name", default=None, max_length=256)
    image_path: str | SkipJsonSchema[None] = None
    export_case_id: str | None = _export_case_id_field()
    ffmpeg_input_args: str | None = Field(
        default=None,
        title="FFmpeg input arguments",
        description="Custom FFmpeg input arguments. If not provided, defaults to timelapse input args.",
    )
    ffmpeg_output_args: str | None = Field(
        default=None,
        title="FFmpeg output arguments",
        description="Custom FFmpeg output arguments. If not provided, defaults to timelapse output args.",
    )
    cpu_fallback: bool = Field(
        default=False,
        title="CPU Fallback",
        description="If true, retry export without hardware acceleration if the initial export fails.",
    )


class ExportRenameBody(BaseModel):
    name: str = Field(title="Friendly name", max_length=256)
