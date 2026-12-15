"""
Tests for event schema.
"""

from collections.abc import Sequence

import obsplus.events.schema as esc
import obspy
import obspy.core.event as ev
import pytest
from obsplus.constants import NSLC
from obsplus.events.json import cat_to_dict
from pydantic import ValidationError


class TestResourceID:
    """Tests for the resource ID"""

    def test_null(self):
        """Ensure Null generates a resource ID a la ObsPy"""
        import obspy

        obspy._debug = True

        rid = esc.ResourceIdentifier()
        assert isinstance(rid.id, str)
        assert len(rid.id)

    def test_defined_resource_id(self):
        """Ensure the defined resource_id sticks."""
        rid = str(ev.ResourceIdentifier())
        out = esc.ResourceIdentifier(id=rid)
        assert out.id == rid


class TestMomentTensor:
    """Tests for the moment tensor model."""

    def test_greens_function_id_round_trip(self):
        """Ensure greens_function_id is a resource id, as in ObsPy."""
        rid = ev.ResourceIdentifier("smi:local/greens_function")
        mt = ev.MomentTensor(greens_function_id=rid, data_used=[])
        out = esc.MomentTensor.model_validate(mt).to_obspy()
        assert out.greens_function_id == rid


class TestWaveformID:
    """Test the waveform id object"""

    def test_seed_id(self):
        """Ensure the seed id is valid."""
        seed_id = "UU.TMU.01.HHZ"
        out = esc.WaveformStreamID(seed_string=seed_id)
        for name, value in zip(NSLC, seed_id.split(".")):
            assert getattr(out, f"{name}_code") == value

    def test_obspy_input_unchanged(self, recwarn):
        """Ensure validating an ObsPy waveform id does not modify it."""
        wid = ev.WaveformStreamID(seed_string="UU.TMU.01.HHZ")
        out = esc.WaveformStreamID.model_validate(wid)
        assert out.seed_string == "UU.TMU.01.HHZ"
        assert "seed_string" not in wid.__dict__
        assert not [w for w in recwarn if "seed_string" in str(w.message)]

    def test_missing_codes(self):
        """Ensure waveform ids with missing codes, eg no location, work."""
        wid = ev.WaveformStreamID("UU", "TMU", None, "HHZ")
        pick = ev.Pick(waveform_id=wid)
        out = esc.Pick.model_validate(pick)
        assert out.waveform_id.seed_string == "UU.TMU..HHZ"
        assert out.to_obspy().waveform_id == wid
        assert esc.WaveformStreamID().to_obspy() == ev.WaveformStreamID()

    def test_invalid_input(self):
        """Ensure input which is not a waveform id raises a ValidationError."""
        with pytest.raises(ValidationError):
            esc.WaveformStreamID.model_validate("UU.TMU.01.HHZ")


class TestEvent:
    """Test for event model."""

    def test_resource_id(self):
        """Ensure the ResourceID gets created."""
        out = esc.Event()
        assert out.resource_id is not None

    def test_non_mutable_defaults(self):
        """
        Ensure appending to a default list in one instances doesn't effect others.
        """
        ev1 = esc.Event()
        ev2 = esc.Event()
        ev1.comments.append("bob")
        assert "bob" in ev1.comments
        assert not len(ev2.comments)


class TestEmptyListDefaults:
    """Tests for list attributes that are not set."""

    def test_moment_tensor_to_obspy(self):
        """Ensure a default moment tensor converts to ObsPy."""
        out = esc.MomentTensor().to_obspy()
        assert out.data_used == []

    def test_catalog_to_obspy_writes_quakeml(self, tmp_path):
        """Ensure a default catalog converts to ObsPy and writes QuakeML."""
        out = esc.Catalog().to_obspy()
        assert out.comments == []
        out.write(tmp_path / "catalog.xml", "QUAKEML")


class TestConversions:
    """Tests for converting ObsPy catalogs to json."""

    def assert_lens_equal(self, obj1, obj2):
        """
        Transverse common attributes of obj1 and obj2, assert list-likes
        are equal.
        """
        # check sequences
        if isinstance(obj1, Sequence) and not isinstance(obj1, str):
            assert isinstance(obj2, Sequence)
            assert len(obj1) == len(obj2)
            # recurse
            for sub1, sub2 in zip(obj1, obj2):
                self.assert_lens_equal(sub1, sub2)
        # if working with non sequence
        else:
            # get overlapping attributes
            overlaps = set(dir(obj1)) & set(dir(obj2))
            for overlap in {x for x in overlaps if not x.startswith("_")}:
                # any attributes which are common and collections check
                sub1, sub2 = getattr(obj1, overlap), getattr(obj2, overlap)
                if isinstance(sub1, Sequence):
                    self.assert_lens_equal(sub1, sub2)

    def test_from_simple_obspy(self):
        """Test converting from a simple obspy catalog"""
        event = obspy.read_events()[0]
        pydantic_event = esc.Event.model_validate(event)
        assert isinstance(pydantic_event, esc.Event)

    def test_to_obspy_no_warnings(self, recwarn):
        """
        Ensure to_obspy emits no warnings, eg pydantic's deprecation of
        model_fields on instances.
        """
        pycat = esc.Catalog.model_validate(obspy.read_events())
        recwarn.clear()
        pycat.to_obspy()
        assert not [w for w in recwarn if w.filename == esc.__file__]

    def test_from_obspy_catalog(self, test_catalog):
        """Ensure pydantic models can be generated from Obspy objects"""
        out = esc.Catalog.model_validate(test_catalog)
        assert isinstance(out, esc.Catalog)
        assert len(out.events) == len(test_catalog.events)
        self.assert_lens_equal(out, test_catalog)

    def test_focal_mechanism_round_trip(self):
        """Ensure axis and nodal plane errors and moment tensor comments are kept."""
        err = ev.QuantityError(uncertainty=5.0)
        axis = ev.Axis(azimuth=10.0, plunge=20.0, length=1.0, azimuth_errors=err)
        plane = ev.NodalPlane(strike=10.0, dip=20.0, rake=30.0, dip_errors=err)
        fm = ev.FocalMechanism(
            nodal_planes=ev.NodalPlanes(nodal_plane_1=plane),
            principal_axes=ev.PrincipalAxes(t_axis=axis, p_axis=axis),
            moment_tensor=ev.MomentTensor(comments=[ev.Comment(text="hello")]),
        )
        out = esc.FocalMechanism.model_validate(fm).to_obspy()
        assert out == fm

    def test_from_json(self, test_catalog):
        """Ensure the catalog can be created from json."""
        catalog_dict = cat_to_dict(test_catalog)
        out = esc.Catalog.model_validate(catalog_dict)
        assert isinstance(out, esc.Catalog)
        assert len(out.events) == len(catalog_dict["events"])

    def test_to_obspy_scopes_ids_once(self, test_catalog, monkeypatch):
        """
        Ensure each event's resource ids are scoped once; ObsPy's Event
        already does so when created.
        """
        calls = []
        scope = ev.Event.scope_resource_ids

        def _scope(event):
            calls.append(event)
            return scope(event)

        pycat = esc.Catalog.model_validate(test_catalog)
        monkeypatch.setattr(ev.Event, "scope_resource_ids", _scope)
        out = pycat.to_obspy()
        assert len(calls) == len(test_catalog)
        assert out == test_catalog
        for event in out:
            for pick in event.picks:
                assert pick.resource_id.get_referred_object() is pick

    def test_round_trip(self, test_catalog):
        """Test converting from pydantic models to ObsPy."""
        pycat = esc.Catalog.model_validate(test_catalog)
        out = pycat.to_obspy()
        assert out == test_catalog


class TestCatalogSequence:
    """The pydantic Catalog behaves like a sequence of events, as in ObsPy."""

    def test_len_and_index(self, test_catalog):
        """Length and integer indexing match the ObsPy catalog."""
        cat = esc.Catalog.model_validate(test_catalog)
        assert len(cat) == len(test_catalog)
        if not len(cat):
            with pytest.raises(IndexError):
                cat[0]
            return
        assert cat[0] is cat.events[0]
        assert cat[-1] is cat.events[-1]

    def test_iteration_yields_events(self, test_catalog):
        """Iterating gives the events, not (field, value) pairs."""
        cat = esc.Catalog.model_validate(test_catalog)
        events = list(cat)
        assert events == cat.events
        assert all(isinstance(x, esc.Event) for x in events)

    def test_slice_returns_catalog(self, test_catalog):
        """A slice is a Catalog with the selected events and same metadata."""
        cat = esc.Catalog.model_validate(test_catalog)
        cat.description = "test"
        sub = cat[1:]
        assert isinstance(sub, esc.Catalog)
        assert sub.events == cat.events[1:]
        assert sub.description == "test"
        assert len(cat) == len(test_catalog)  # the original is unchanged

    def test_model_dump_unchanged(self, test_catalog):
        """Serialization still sees the fields."""
        cat = esc.Catalog.model_validate(test_catalog)
        dumped = cat.model_dump()
        assert len(dumped["events"]) == len(test_catalog)
        assert esc.Catalog.model_validate(dumped).to_obspy() == test_catalog
