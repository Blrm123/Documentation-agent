import Link from "next/link";

import { db } from "@/lib/db";
import ReviewSidebar from "@/components/ReviewSidebar";

export const dynamic = "force-dynamic";

export default async function ReviewLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  const documents = await db.listDocs();

  return (
    <div className="grid gap-4 lg:grid-cols-[15rem_minmax(0,1fr)]">
      <aside className="lg:sticky lg:top-20 lg:self-start">
        <ReviewSidebar documents={documents} />
      </aside>

      <section className="min-w-0">{children}</section>
    </div>
  );
}
