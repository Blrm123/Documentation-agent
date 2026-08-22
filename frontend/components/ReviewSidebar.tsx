"use client";

import { useState, useMemo } from "react";
import Link from "next/link";
import { DocVersion } from "@/types";

export default function ReviewSidebar({ documents }: { documents: DocVersion[] }) {
  const [selectedRepo, setSelectedRepo] = useState<string>("all");

  // Extract unique repository IDs
  const repos = useMemo(() => {
    const repoSet = new Set(documents.map((doc) => doc.repoId));
    return Array.from(repoSet).filter(Boolean);
  }, [documents]);

  // Filter documents by selected repo
  const filteredDocs = useMemo(() => {
    if (selectedRepo === "all") return documents;
    return documents.filter((doc) => doc.repoId === selectedRepo);
  }, [documents, selectedRepo]);

  return (
    <div className="overflow-hidden rounded-lg border border-border bg-surface">
      <div className="border-b border-border px-3 py-2.5 space-y-3">
        <div>
          <h2 className="text-sm font-semibold">Generated documentation</h2>
          <p className="mt-0.5 text-xs text-muted">
            {filteredDocs.length} document{filteredDocs.length === 1 ? "" : "s"}
          </p>
        </div>

        {/* Repository Filter */}
        {repos.length > 0 && (
          <div className="flex flex-col gap-1.5">
            <label htmlFor="repo-filter" className="text-xs font-medium text-muted">
              Filter by Project
            </label>
            <select
              id="repo-filter"
              value={selectedRepo}
              onChange={(e) => setSelectedRepo(e.target.value)}
              className="w-full rounded-md border border-border bg-white px-2 py-1.5 text-xs focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent"
            >
              <option value="all">All Projects</option>
              {repos.map((repo) => (
                <option key={repo} value={repo}>
                  {repo}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {filteredDocs.length === 0 ? (
        <p className="px-4 py-5 text-sm text-muted">
          No generated documentation is available yet.
        </p>
      ) : (
        <nav className="max-h-[calc(100vh-12rem)] overflow-y-auto p-1.5">
          {filteredDocs.map((document) => (
            <Link
              key={document.id}
              href={`/review/${document.id}`}
              className="block rounded-md px-2.5 py-2 text-sm transition-colors hover:bg-accent-soft"
              title={document.title}
            >
              <span className="block truncate font-medium">
                {document.title.split("/").at(-1)}
              </span>
              <span className="mt-0.5 block truncate text-xs text-muted">
                {document.title.split("/").slice(-3, -1).join("/")}
              </span>
            </Link>
          ))}
        </nav>
      )}
    </div>
  );
}
