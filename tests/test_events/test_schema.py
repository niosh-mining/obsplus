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


class TestOriginTime:
    """Invalid UTC inputs should be reported at the affected field."""

    @pytest.mark.parametrize("time", [None, "garbage", float("inf")])
    def test_invalid_time(self, time):
        """Bad values must not bypass Pydantic's validation error handling."""
        with pytest.raises(ValidationError) as exc:
            esc.Origin(time=time)
        assert exc.value.errors()[0]["loc"] == ("time",)

    def test_nested_time(self):
        """A catalog error identifies the event and origin containing the time."""
        data = {"events": [{}, {"origins": [{"time": "invalid"}]}]}
        with pytest.raises(ValidationError) as exc:
            esc.Catalog.model_validate(data)
        assert exc.value.errors()[0]["loc"] == ("events", 1, "origins", 0, "time")

    def test_valid_times(self):
        """Preserve UTC conversion, sub-second precision and optional nulls."""
        time = obspy.UTCDateTime("2020-01-01T00:00:00.123456Z")
        assert esc.Origin(time=time).time == time.datetime
        assert esc.Origin(time="2020-01-01T02:00:00.123456+02:00").time == time.datetime
        assert esc.CreationInfo(creation_time=None).creation_time is None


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


class TestWaveformID:
    """Test the waveform id object"""

    def test_seed_id(self):
        """Ensure the seed id is valid."""
        seed_id = "UU.TMU.01.HHZ"
        out = esc.WaveformStreamID(seed_string=seed_id)
        for name, value in zip(NSLC, seed_id.split(".")):
            assert getattr(out, f"{name}_code") == value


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

    def test_from_obspy_catalog(self, test_catalog):
        """Ensure pydantic models can be generated from Obspy objects"""
        out = esc.Catalog.model_validate(test_catalog)
        assert isinstance(out, esc.Catalog)
        assert len(out.events) == len(test_catalog.events)
        self.assert_lens_equal(out, test_catalog)

    def test_from_json(self, test_catalog):
        """Ensure the catalog can be created from json."""
        catalog_dict = cat_to_dict(test_catalog)
        out = esc.Catalog.model_validate(catalog_dict)
        assert isinstance(out, esc.Catalog)
        assert len(out.events) == len(catalog_dict["events"])

    def test_round_trip(self, test_catalog):
        """Test converting from pydantic models to ObsPy."""
        pycat = esc.Catalog.model_validate(test_catalog)
        out = pycat.to_obspy()
        assert out == test_catalog
