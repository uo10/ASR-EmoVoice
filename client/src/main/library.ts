import { DatabaseSync } from 'node:sqlite'
import { randomUUID } from 'node:crypto'
import {
  analysisSchema,
  type EmotionAnalysis,
  type Library,
  type Message,
  type StoredMessage,
} from '../shared/contracts'

export class ConversationDB {
  private db: DatabaseSync
  active: string
  constructor(file: string) {
    this.db = new DatabaseSync(file)
    this.db.exec(`
    PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,title TEXT NOT NULL,updated INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY,session TEXT NOT NULL REFERENCES sessions(id),
      role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, analysis TEXT);
    CREATE INDEX IF NOT EXISTS by_session ON messages(session,id);
    CREATE TABLE IF NOT EXISTS current(slot INTEGER PRIMARY KEY CHECK(slot=1), session TEXT REFERENCES sessions(id));
   `)
    const columns = this.db.prepare('PRAGMA table_info(messages)').all() as { name: string }[]
    if (!columns.some((c) => c.name === 'analysis')) {
      this.db.exec('ALTER TABLE messages ADD COLUMN analysis TEXT')
    }
    this.active = String(this.db.prepare('SELECT session FROM current').get()?.session ?? '')
    if (!this.active) this.select(null)
  }
  select(id: string | null) {
    if (id === null) {
      // Reuse a blank draft instead of accumulating abandoned empty conversations.
      id = String(
        this.db.prepare("SELECT id FROM sessions WHERE title='' LIMIT 1").get()?.id ?? randomUUID(),
      )
      this.db.prepare("INSERT OR IGNORE INTO sessions VALUES(?,'',?)").run(id, Date.now())
    }
    this.db.prepare('INSERT OR REPLACE INTO current VALUES(1,?)').run(id)
    this.active = id
  }
  snapshot(): Library {
    const rows = this.db
      .prepare('SELECT id,role,content,analysis FROM messages WHERE session=? ORDER BY id')
      .all(this.active) as {
      id: number
      role: 'user' | 'assistant'
      content: string
      analysis: string | null
    }[]
    const messages: StoredMessage[] = rows.map(({ id, role, content, analysis }) => {
      if (!analysis) return { id, role, content }
      try {
        const parsed = analysisSchema.safeParse(JSON.parse(analysis))
        return parsed.success ? { id, role, content, analysis: parsed.data } : { id, role, content }
      } catch {
        return { id, role, content }
      }
    })
    return {
      active: this.active,
      sessions: this.db
        .prepare('SELECT * FROM sessions ORDER BY updated DESC,rowid DESC')
        .all() as Library['sessions'],
      messages,
    }
  }
  history(): Message[] {
    return (
      this.db
        .prepare('SELECT role,content FROM messages WHERE session=? ORDER BY id DESC LIMIT 6')
        .all(this.active) as Message[]
    ).reverse()
  }
  append({ role, content }: Message): number {
    this.db.exec('BEGIN')
    try {
      const info = this.db
        .prepare('INSERT INTO messages(session,role,content) VALUES(?,?,?)')
        .run(this.active, role, content)
      this.db
        .prepare(
          "UPDATE sessions SET updated=?,title=CASE WHEN title='' THEN substr(?,1,32) ELSE title END WHERE id=?",
        )
        .run(Date.now(), content, this.active)
      this.db.exec('COMMIT')
      return Number(info.lastInsertRowid)
    } catch (error) {
      this.db.exec('ROLLBACK')
      throw error
    }
  }
  setAnalysis(messageId: number, analysis: EmotionAnalysis) {
    this.db
      .prepare('UPDATE messages SET analysis=? WHERE id=? AND session=?')
      .run(JSON.stringify(analysis), messageId, this.active)
  }
  close() {
    this.db.close()
  }
}
