// Replays an action string on a packed grid, following MiniGrid's rules.
(function (root) {
  const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];
  const MOVABLE = new Set(['key', 'ball', 'box']);
  const VIEW = 7;

  class Sim {
    constructor(run, oneway) {
      this.run = run;
      this.oneway = oneway;
      this.height = run.grid.rows.length;
      this.width = run.grid.rows[0].length;
      this.reset();
    }

    reset() {
      this.step = 0;
      this.cells = new Map();
      for (const [x, y, type, color, state] of this.run.grid.things) {
        this.cells.set(this.key(x, y), { type, color, state });
      }
      [this.x, this.y, this.dir] = this.run.grid.agent;
      this.carrying = null;
      this.seen = new Set();
      this.look();
    }

    key(x, y) { return y * this.width + x; }
    isWall(x, y) {
      return x < 0 || y < 0 || x >= this.width || y >= this.height || this.run.grid.rows[y][x] === '#';
    }
    at(x, y) { return this.cells.get(this.key(x, y)) || null; }

    seek(step) {
      if (step < this.step) this.reset();
      while (this.step < step) this.act(this.run.actions[this.step]);
    }

    act(a) {
      const fx = this.x + DX[this.dir], fy = this.y + DY[this.dir];
      const front = this.at(fx, fy), wall = this.isWall(fx, fy);
      if (a === 'L') this.dir = (this.dir + 3) % 4;
      else if (a === 'R') this.dir = (this.dir + 1) % 4;
      else if (a === 'F') {
        if (!wall && (!front || (front.type === 'door' && front.state === 'open'))) {
          const left = this.at(this.x, this.y);
          this.x = fx; this.y = fy;
          if (this.oneway && left && left.type === 'door') left.state = 'locked';
        }
      } else if (a === 'P') {
        if (front && MOVABLE.has(front.type) && !this.carrying) {
          this.carrying = front;
          this.cells.delete(this.key(fx, fy));
        }
      } else if (a === 'D') {
        if (!wall && !front && this.carrying) {
          this.cells.set(this.key(fx, fy), this.carrying);
          this.carrying = null;
        }
      } else if (a === 'T' && front && front.type === 'door') {
        if (front.state === 'locked') {
          // The key stays in hand after unlocking
          if (this.carrying && this.carrying.type === 'key' && this.carrying.color === front.color) front.state = 'open';
        } else front.state = front.state === 'open' ? 'closed' : 'open';
      }
      this.step++;
      this.look();
    }

    // World position of a cell in the 7x7 view (agent at vx=3, vy=6, facing vy=0)
    viewToWorld(vx, vy) {
      const right = vx - 3, fwd = VIEW - 1 - vy, r = (this.dir + 1) % 4;
      return [this.x + fwd * DX[this.dir] + right * DX[r],
              this.y + fwd * DY[this.dir] + right * DY[r]];
    }

    opaque(x, y) {
      if (this.isWall(x, y)) return true;
      const c = this.at(x, y);
      return !!c && c.type === 'door' && c.state !== 'open';
    }

    // Same sweep as MiniGrid's process_vis
    look() {
      const vis = Array.from({ length: VIEW }, () => Array(VIEW).fill(false));
      vis[3][VIEW - 1] = true;
      const spread = (i, j, di) => {
        if (!vis[i][j] || this.opaque(...this.viewToWorld(i, j))) return;
        vis[i + di][j] = true;
        if (j > 0) { vis[i + di][j - 1] = true; vis[i][j - 1] = true; }
      };
      for (let j = VIEW - 1; j >= 0; j--) {
        for (let i = 0; i < VIEW - 1; i++) spread(i, j, 1);
        for (let i = VIEW - 1; i > 0; i--) spread(i, j, -1);
      }
      this.visible = vis;
      this.inView = new Set();
      for (let i = 0; i < VIEW; i++) for (let j = 0; j < VIEW; j++) {
        const [x, y] = this.viewToWorld(i, j);
        if (vis[i][j] && x >= 0 && y >= 0 && x < this.width && y < this.height) {
          this.inView.add(this.key(x, y));
          this.seen.add(this.key(x, y));
        }
      }
    }
  }

  root.Sim = Sim;
})(typeof window === 'undefined' ? globalThis : window);
