"""Permanent cleanup of retired Lab checkpoint objects on a private Hugging Face repo."""
from __future__ import annotations

import re
from typing import Any


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def sha(value):
    value = str(value or "").removeprefix("sha256:").lower()
    return value if re.fullmatch("[0-9a-f]{64}", value) else ""


def tree_oid(entry):
    lfs = field(entry, "lfs")
    return sha(field(lfs, "sha256") or field(lfs, "oid"))


def _refs(api, args):
    refs = api.list_repo_refs(**args, include_pull_requests=True)
    tips = {}
    for kind in ("branches", "tags", "converts", "pull_requests"):
        for ref in field(refs, kind) or ():
            name = field(ref, "ref")
            commit = field(ref, "target_commit")
            if not name or not commit:
                raise ValueError("Incomplete Hub reference listing")
            tips[name] = commit
    if "refs/heads/main" not in tips:
        raise ValueError("Could not verify the main branch")
    return tips


def _inventory(api, args):
    objects = {}
    for entry in api.list_lfs_files(**args):
        # The pinned Hub client sends file_oid to the deletion endpoint, not oid.
        key = sha(field(entry, "file_oid"))
        if not key:
            raise ValueError("Incomplete Hub large-file inventory")
        objects[key] = entry
    return objects


def _protected(api, args, tips, retained):
    live = set()
    main = tips["refs/heads/main"]
    found = {}
    for commit in set(tips.values()):
        for entry in api.list_repo_tree(**args, revision=commit, recursive=True, path_in_repo=None):
            if field(entry, "type") == "directory" or type(entry).__name__ == "RepoFolder":
                continue
            path = field(entry, "path")
            key = tree_oid(entry)
            if not path or (not key and (field(entry, "lfs") is not None or field(entry, "xet_hash")
                                       or int(field(entry, "size") or 0) >= 10_000_000)):
                raise ValueError("Incomplete object metadata in a live Hub revision")
            if key:
                live.add(key)
            if commit == main and path in retained:
                found[path] = key
    if set(found) != set(retained) or any(key and key != found[path] for path, key in retained.items()):
        raise ValueError("Retained checkpoint list changed during cleanup")
    return live


def purge_retired(client, plans: dict[str, dict[str, Any]], *, verify_only=False):
    """Remove only retired model bytes, preserving every live ref and non-model file."""
    api = client._get_api()
    args = dict(repo_id=client.repo_id, repo_type="model", token=client.token)
    report = dict(verified=False, deleted=0, deleted_bytes=0, protected=0, remaining=0,
                  unmatched=0, candidates=0, warning=None)
    operations = ["list_lfs_files", "list_repo_refs"]
    if not verify_only:
        operations.append("permanently_delete_lfs_files")
    for operation in operations:
        if not callable(getattr(api, operation, None)):
            report["warning"] = "Hub client lacks " + operation + ". Install the project's pinned huggingface-hub version."
            return report
    if not client.private or field(api.repo_info(**args, files_metadata=False), "private") is not True:
        raise ValueError("Private repository could not be confirmed")
    retained, removed, prefixes = {}, {}, set()
    for pid, plan in plans.items():
        if not re.fullmatch("[a-z0-9-]+", pid) or plan.get("verify_error") or plan.get("missing_kept"):
            raise ValueError("Could not verify the retained models")
        prefix = f"project-{pid}/models/"
        prefixes.add(prefix)
        for name in plan["actual_after"]:
            retained[prefix + name] = plan.get("retained_oids", {}).get(name, "")
        for name, key in plan.get("removed_oids", {}).items():
            if name in plan["deleted_ok"] and sha(key):
                removed[sha(key)] = prefix + name

    tips = _refs(api, args)
    inventory = _inventory(api, args)
    live = _protected(api, args, tips, retained)
    # A partial or incompatible inventory must never be mistaken for an empty
    # repository. Refuse to rewrite pointers if the two Hub views disagree.
    if live - inventory.keys():
        raise ValueError("Hub large-file inventory is incomplete. Retry after uploads finish.")
    candidates = {}
    unmatched = {}
    for key, obj in inventory.items():
        path = str(field(obj, "filename") or "").lstrip("/")
        known = key in removed
        # A filename is only a hint. Never delete a live object, even if that
        # same content also appeared under a different, now-deleted filename.
        scoped = (any(path.startswith(prefix) for prefix in prefixes)
                  and path.lower().endswith((".pt", ".safetensors", ".bin", ".ckpt"))
                  and not set(path.split("/")).intersection({"", ".", ".."}) and "\\" not in path)
        if key in live:
            if known or (scoped and path not in retained):
                report["protected"] += 1
            continue
        if path in retained and not retained[path]:
            report["unmatched"] += 1
            continue
        if known or scoped:
            candidates[key] = obj
        elif re.fullmatch(r"v[0-9]+_step-[0-9]+\.pt", path):
            unmatched.setdefault(path, set()).add(key)

    # Some Hub inventories only carry a basename. Resolve it against the
    # persistent version spec and require the full object checksum to agree.
    if unmatched:
        for row in client.list_files():
            path = row["path"]
            match = re.fullmatch(r"(project-([a-z0-9-]+))/specs/(v[0-9]+_step-[0-9]+)_specs\.json", path)
            if not match or match[2] not in plans:
                continue
            name = match[3] + ".pt"
            if name not in unmatched or int(row.get("size") or 0) > 2_000_000:
                continue
            doc = client.download_json(path) or {}
            key = sha(doc.get("sha256"))
            if (key in unmatched[name] and doc.get("project_id") == match[2]
                    and doc.get("hf_file_id") == f"{match[1]}/models/{name}"):
                candidates[key] = inventory[key]
                unmatched[name].remove(key)
        report["unmatched"] += sum(map(len, unmatched.values()))

    report["candidates"] = len(candidates)
    if verify_only:
        # Opening a project is read-only, including when there are retired objects.
        report["remaining"] = len(candidates)
        report["remaining_bytes"] = sum(int(field(obj, "size") or 0) for obj in candidates.values())
        report["verified"] = not candidates and not report["unmatched"]
        return report
    if candidates:
        if tips != _refs(api, args):
            raise ValueError("Repository changed during cleanup. Retry the scan.")
        api.permanently_delete_lfs_files(**args, lfs_files=list(candidates.values()), rewrite_history=True)
        after = _inventory(api, args)
        gone = candidates.keys() - after.keys()
        report["deleted"] = len(gone)
        report["deleted_bytes"] = sum(int(field(candidates[k], "size") or 0) for k in gone)
        report["remaining"] = len(candidates) - len(gone)
        if live - after.keys():
            raise ValueError("Hub no longer lists a protected large file. Inspect the repository.")
        # The rewrite changes commit IDs. Check the new live tree, too.
        _protected(api, args, _refs(api, args), retained)
    if report["remaining"]:
        report["warning"] = "Hub still lists retired checkpoint data. Retry the cleanup after the Hub refreshes."
    elif report["unmatched"]:
        report["warning"] = "Some historical checkpoint names could not be tied to this project. Their data was kept."
    report["verified"] = not report["warning"]
    return report
