# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""チームプロファイルの検索。"""

from typing import Any, Dict


def get_team_profile_from_data(
    team_name: str, team_profiles: Dict[str, Any]
) -> Dict[str, Any]:
    """Get team profile by name with fuzzy matching from provided data."""
    profiles = team_profiles.get("profiles", {})
    default_profile = team_profiles.get("default_profile", {})

    # Exact match
    if team_name in profiles:
        return profiles[team_name]

    # Case-insensitive partial match
    name_lower = team_name.lower()
    for key, profile in profiles.items():
        if key.lower() in name_lower or name_lower in key.lower():
            return profile

    return default_profile


def get_team_reading_from_data(team_key: str, team_profiles: Dict[str, Any]) -> str:
    """Get team name reading from provided data."""
    profile = get_team_profile_from_data(team_key, team_profiles)
    return profile.get("reading", team_key)
